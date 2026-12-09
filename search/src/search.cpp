#include "geometry_msgs/msg/point_stamped.hpp"
#include "geometry_msgs/msg/pose.hpp"
#include "navigation/navigation.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2/exceptions.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include "visualization_msgs/msg/marker.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;

geometry_msgs::msg::Pose::SharedPtr MakePose(double x, double y, double yaw) {
    auto pose = std::make_shared<geometry_msgs::msg::Pose>();
    pose->position.x = x;
    pose->position.y = y;

    tf2::Quaternion q;
    q.setRPY(0.0, 0.0, yaw);
    pose->orientation = tf2::toMsg(q);
    return pose;
}

struct PersonEstimate {
    double x;
    double y;
    double z;
    int count;
};

class PersonTrackerNode : public rclcpp::Node {
public:
    PersonTrackerNode()
        : Node("search_tracker"),
          tf_buffer_(this->get_clock()),
          tf_listener_(tf_buffer_) {
        marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
            "/persons_marker", 10);

        camera_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
            "/rgbd_camera/camera_info",
            rclcpp::SensorDataQoS(),
            std::bind(&PersonTrackerNode::CameraInfoCallback, this, std::placeholders::_1));

        depth_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/rgbd_camera/depth_image",
            rclcpp::SensorDataQoS(),
            std::bind(&PersonTrackerNode::DepthCallback, this, std::placeholders::_1));

        detections_sub_ = this->create_subscription<vision_msgs::msg::Detection2DArray>(
            "/detections",
            10,
            std::bind(&PersonTrackerNode::DetectionsCallback, this, std::placeholders::_1));
    }

    std::vector<PersonEstimate> GetConfirmedPeople() const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<PersonEstimate> confirmed;
        for (const auto &p : people_) {
            if (p.count >= 2) {
                confirmed.push_back(p);
            }
        }
        return confirmed;
    }

    size_t GetDiscardedSingleCount() const {
        std::lock_guard<std::mutex> lock(mutex_);
        size_t discarded = 0;
        for (const auto &p : people_) {
            if (p.count < 2) {
                ++discarded;
            }
        }
        return discarded;
    }

private:
    static constexpr double kMergeRadius = 0.6;
    static constexpr size_t kMaxDepthBuffer = 60;
    static constexpr double kMaxDepthTimeDiffSec = 0.03;
    static constexpr float kMinValidDepth = 0.2f;
    static constexpr float kMaxValidDepth = 25.0f;
    static constexpr float kMaxPersonDepth = 6.0f;

    void CameraInfoCallback(const sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (has_camera_info_) {
            return;
        }
        fx_ = msg->k[0];
        fy_ = msg->k[4];
        cx_ = msg->k[2];
        cy_ = msg->k[5];
        if (fx_ > 0.0 && fy_ > 0.0) {
            has_camera_info_ = true;
            RCLCPP_INFO(
                this->get_logger(),
                "Camera intrinsics ready: fx=%.2f, fy=%.2f, cx=%.2f, cy=%.2f",
                fx_, fy_, cx_, cy_);
        }
    }

    void DepthCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        depth_buffer_.push_back(msg);
        if (depth_buffer_.size() > kMaxDepthBuffer) {
            depth_buffer_.pop_front();
        }
    }

    sensor_msgs::msg::Image::ConstSharedPtr FindClosestDepthLocked(
        const rclcpp::Time &target_stamp) const {
        sensor_msgs::msg::Image::ConstSharedPtr best_msg;
        double best_diff = std::numeric_limits<double>::infinity();

        for (const auto &depth_msg : depth_buffer_) {
            double diff = std::abs((rclcpp::Time(depth_msg->header.stamp) - target_stamp).seconds());
            if (diff < best_diff) {
                best_diff = diff;
                best_msg = depth_msg;
            }
        }

        if (!best_msg || best_diff > kMaxDepthTimeDiffSec) {
            return nullptr;
        }
        return best_msg;
    }

    bool ReadDepthPixel(
        const sensor_msgs::msg::Image &img,
        int row,
        int col,
        float &depth_m) const {
        if (img.encoding == "32FC1") {
            const size_t offset = static_cast<size_t>(row) * img.step + static_cast<size_t>(col) * sizeof(float);
            if (offset + sizeof(float) > img.data.size()) {
                return false;
            }
            std::memcpy(&depth_m, &img.data[offset], sizeof(float));
        } else if (img.encoding == "16UC1") {
            const size_t offset = static_cast<size_t>(row) * img.step + static_cast<size_t>(col) * sizeof(uint16_t);
            if (offset + sizeof(uint16_t) > img.data.size()) {
                return false;
            }
            uint16_t raw_mm = 0;
            std::memcpy(&raw_mm, &img.data[offset], sizeof(uint16_t));
            if (raw_mm == 0) {
                return false;
            }
            depth_m = static_cast<float>(raw_mm) * 0.001f;
        } else {
            return false;
        }

        return std::isfinite(depth_m) && depth_m >= kMinValidDepth && depth_m <= kMaxValidDepth;
    }

    bool ComputeMedianBoxDepth(
        const sensor_msgs::msg::Image &depth_img,
        double center_x,
        double center_y,
        double size_x,
        double size_y,
        float &median_depth) const {
        const int width = static_cast<int>(depth_img.width);
        const int height = static_cast<int>(depth_img.height);
        if (width <= 0 || height <= 0) {
            return false;
        }

        // Sample the upper-torso core (central 30% width, upper-middle height)
        // to avoid background shelves visible around legs, arms, and head.
        const double half_w = std::max(1.0, 0.15 * size_x);
        const int u_min = std::clamp(static_cast<int>(std::floor(center_x - half_w)), 0, width - 1);
        const int u_max = std::clamp(static_cast<int>(std::ceil(center_x + half_w)), 0, width - 1);
        const int v_min = std::clamp(static_cast<int>(std::floor(center_y - 0.20 * size_y)), 0, height - 1);
        const int v_max = std::clamp(static_cast<int>(std::ceil(center_y + 0.10 * size_y)), 0, height - 1);

        std::vector<float> valid_depths;
        valid_depths.reserve(static_cast<size_t>((u_max - u_min + 1) * (v_max - v_min + 1)));

        for (int v = v_min; v <= v_max; ++v) {
            for (int u = u_min; u <= u_max; ++u) {
                float d = 0.0f;
                if (ReadDepthPixel(depth_img, v, u, d)) {
                    valid_depths.push_back(d);
                }
            }
        }

        if (valid_depths.empty()) {
            return false;
        }

        // Anchor on the foreground (25th percentile) and drop rays hitting walls behind the torso.
        std::sort(valid_depths.begin(), valid_depths.end());
        const float fg_anchor = valid_depths[valid_depths.size() / 4];
        std::vector<float> fg_depths;
        fg_depths.reserve(valid_depths.size());
        for (float d : valid_depths) {
            if (d <= fg_anchor + 0.45f) {
                fg_depths.push_back(d);
            }
        }

        if (fg_depths.empty()) {
            return false;
        }
        median_depth = fg_depths[fg_depths.size() / 2];
        return true;
    }

    void ConsolidateClustersLocked() {
        bool merged = true;
        while (merged) {
            merged = false;
            for (size_t i = 0; i < people_.size() && !merged; ++i) {
                for (size_t j = i + 1; j < people_.size(); ++j) {
                    const double dist = std::hypot(people_[i].x - people_[j].x, people_[i].y - people_[j].y);
                    if (dist <= kMergeRadius) {
                        const int total = people_[i].count + people_[j].count;
                        people_[i].x = (people_[i].x * people_[i].count + people_[j].x * people_[j].count) / total;
                        people_[i].y = (people_[i].y * people_[i].count + people_[j].y * people_[j].count) / total;
                        people_[i].z = (people_[i].z * people_[i].count + people_[j].z * people_[j].count) / total;
                        people_[i].count = total;
                        people_.erase(people_.begin() + static_cast<ptrdiff_t>(j));
                        merged = true;
                        break;
                    }
                }
            }
        }
    }

    void DetectionsCallback(const vision_msgs::msg::Detection2DArray::ConstSharedPtr msg) {
        if (msg->detections.empty()) {
            return;
        }

        double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
        sensor_msgs::msg::Image::ConstSharedPtr depth_msg;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!has_camera_info_) {
                return;
            }
            fx = fx_;
            fy = fy_;
            cx = cx_;
            cy = cy_;
            depth_msg = FindClosestDepthLocked(rclcpp::Time(msg->header.stamp));
        }

        if (!depth_msg) {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(),
                *this->get_clock(),
                2000,
                "No synchronized depth image found for detection timestamp");
            return;
        }

        bool updated = false;
        for (const auto &det : msg->detections) {
            const double u = det.bbox.center.position.x;
            const double v = det.bbox.center.position.y;
            const double half_box_w = 0.5 * det.bbox.size_x;
            if (u - half_box_w < 2.0 || u + half_box_w > static_cast<double>(depth_msg->width) - 2.0) {
                continue;
            }

            float depth_m = 0.0f;
            if (!ComputeMedianBoxDepth(*depth_msg, u, v, det.bbox.size_x, det.bbox.size_y, depth_m)) {
                continue;
            }
            if (depth_m > kMaxPersonDepth) {
                continue;
            }

            geometry_msgs::msg::PointStamped pt_cam;
            pt_cam.header = msg->header;
            if (pt_cam.header.frame_id.empty()) {
                pt_cam.header.frame_id = depth_msg->header.frame_id;
            }
            pt_cam.point.x = (u - cx) * static_cast<double>(depth_m) / fx;
            pt_cam.point.y = (v - cy) * static_cast<double>(depth_m) / fy;
            pt_cam.point.z = static_cast<double>(depth_m);

            geometry_msgs::msg::PointStamped pt_map;
            try {
                pt_map = tf_buffer_.transform(pt_cam, "map", tf2::durationFromSec(0.15));
            } catch (const tf2::TransformException &ex) {
                RCLCPP_WARN_THROTTLE(
                    this->get_logger(),
                    *this->get_clock(),
                    2000,
                    "TF2 transform to map failed: %s",
                    ex.what());
                continue;
            }

            {
                std::lock_guard<std::mutex> lock(mutex_);
                size_t best_idx = people_.size();
                double best_dist = kMergeRadius;
                for (size_t i = 0; i < people_.size(); ++i) {
                    const double dist = std::hypot(pt_map.point.x - people_[i].x, pt_map.point.y - people_[i].y);
                    if (dist <= best_dist) {
                        best_dist = dist;
                        best_idx = i;
                    }
                }

                if (best_idx < people_.size()) {
                    auto &p = people_[best_idx];
                    p.count += 1;
                    p.x += (pt_map.point.x - p.x) / p.count;
                    p.y += (pt_map.point.y - p.y) / p.count;
                    p.z += (pt_map.point.z - p.z) / p.count;
                    ConsolidateClustersLocked();
                } else {
                    people_.push_back(PersonEstimate{pt_map.point.x, pt_map.point.y, pt_map.point.z, 1});
                }
                updated = true;
            }
        }

        if (updated) {
            PublishMarkers();
        }
    }

    void PublishMarkers() {
        visualization_msgs::msg::MarkerArray array;

        visualization_msgs::msg::Marker clear_marker;
        clear_marker.header.frame_id = "map";
        clear_marker.header.stamp = this->now();
        clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
        array.markers.push_back(clear_marker);

        std::vector<PersonEstimate> snapshot;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            snapshot = people_;
        }

        int id = 0;
        for (const auto &p : snapshot) {
            if (p.count < 2) {
                continue;
            }

            visualization_msgs::msg::Marker sphere;
            sphere.header.frame_id = "map";
            sphere.header.stamp = this->now();
            sphere.ns = "persons";
            sphere.id = id++;
            sphere.type = visualization_msgs::msg::Marker::SPHERE;
            sphere.action = visualization_msgs::msg::Marker::ADD;
            sphere.pose.position.x = p.x;
            sphere.pose.position.y = p.y;
            sphere.pose.position.z = 0.9;
            sphere.pose.orientation.w = 1.0;
            sphere.scale.x = 0.45;
            sphere.scale.y = 0.45;
            sphere.scale.z = 0.45;
            sphere.color.r = 1.0f;
            sphere.color.g = 0.15f;
            sphere.color.b = 0.15f;
            sphere.color.a = 0.95f;
            array.markers.push_back(sphere);

            visualization_msgs::msg::Marker label;
            label.header.frame_id = "map";
            label.header.stamp = sphere.header.stamp;
            label.ns = "persons_label";
            label.id = id++;
            label.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
            label.action = visualization_msgs::msg::Marker::ADD;
            label.pose.position.x = p.x;
            label.pose.position.y = p.y;
            label.pose.position.z = 1.6;
            label.pose.orientation.w = 1.0;
            label.scale.z = 0.4;
            label.color.r = 1.0f;
            label.color.g = 1.0f;
            label.color.b = 1.0f;
            label.color.a = 1.0f;
            label.text = "Person (" + std::to_string(p.count) + ")";
            array.markers.push_back(label);
        }

        marker_pub_->publish(array);
    }

    mutable std::mutex mutex_;
    bool has_camera_info_ = false;
    double fx_ = 0.0;
    double fy_ = 0.0;
    double cx_ = 0.0;
    double cy_ = 0.0;

    std::deque<sensor_msgs::msg::Image::ConstSharedPtr> depth_buffer_;
    std::vector<PersonEstimate> people_;

    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;

    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
    rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr detections_sub_;
};

bool WaitForNavTask(Navigator &navigator) {
    while (rclcpp::ok() && !navigator.IsTaskComplete()) {
        std::this_thread::sleep_for(100ms);
    }
    return rclcpp::ok();
}

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);

    auto navigator = std::make_shared<Navigator>(true, false);
    auto tracker = std::make_shared<PersonTrackerNode>();
    auto logger = rclcpp::get_logger("search");

    rclcpp::executors::SingleThreadedExecutor tracker_executor;
    tracker_executor.add_node(tracker);
    std::thread tracker_thread([&tracker_executor]() {
        tracker_executor.spin();
    });

    std::vector<geometry_msgs::msg::Pose::SharedPtr> waypoints = {
        MakePose(2.12, -21.17, 1.33), // start
        MakePose(9.68, -22.57, -0.17),
        MakePose(9.26, -16.21, 1.64),
        MakePose(11.24, -7.63, 1.33),
        MakePose(2.40, -6.45, 2.43),
        MakePose(-4.54, -1.69, 3.07),
        MakePose(-7.54, -12.55, -1.83),
        MakePose(-6.94, -22.21, -1.50),
        MakePose(-12.58, -14.65, 2.22),
        MakePose(-13.84, -0.49, 1.66),
        MakePose(6.72, 2.30, 0.14),
        MakePose(12.74, 6.59, 0.61),
        MakePose(-6.10, 7.31, 3.11),
        MakePose(-8.44, 12.11, 2.02),
        MakePose(0.56, 16.55, 0.45),
        MakePose(10.64, 17.15, 0.05),
        MakePose(2.48, 22.49, 2.57),
        MakePose(-5.20, 20.21, -2.84),
        MakePose(-8.38, 23.81, 2.29),
        MakePose(-11.02, 16.31, -1.90),
        MakePose(-13.54, 10.91, -2.01),
    };

    navigator->SetInitialPose(waypoints.front());
    navigator->WaitUntilNav2Active();

    // Spin at the start pose before heading to the remaining waypoints.
    RCLCPP_INFO(logger, "Waypoint 0/%zu (start): spinning 360 deg", waypoints.size() - 1);
    if (navigator->Spin(2.0 * M_PI)) {
        WaitForNavTask(*navigator);
    }

    for (size_t i = 1; i < waypoints.size() && rclcpp::ok(); ++i) {
        RCLCPP_INFO(
            logger,
            "Going to waypoint %zu/%zu (%.2f, %.2f)",
            i, waypoints.size() - 1,
            waypoints[i]->position.x, waypoints[i]->position.y);

        if (!navigator->GoToPose(waypoints[i])) {
            RCLCPP_WARN(logger, "Failed to send GoToPose for waypoint %zu, skipping", i);
            continue;
        }
        if (!WaitForNavTask(*navigator)) {
            break;
        }

        RCLCPP_INFO(logger, "Waypoint %zu/%zu reached, spinning 360 deg", i, waypoints.size() - 1);
        if (navigator->Spin(2.0 * M_PI)) {
            WaitForNavTask(*navigator);
        } else {
            RCLCPP_WARN(logger, "Spin failed at waypoint %zu", i);
        }
    }

    if (rclcpp::ok()) {
        RCLCPP_INFO(logger, "Search complete. Returning to start pose (%.2f, %.2f)",
                    waypoints.front()->position.x, waypoints.front()->position.y);
        if (navigator->GoToPose(waypoints.front())) {
            WaitForNavTask(*navigator);
        } else {
            RCLCPP_WARN(logger, "Failed to return to start pose");
        }
    }

    const auto confirmed = tracker->GetConfirmedPeople();
    const size_t discarded = tracker->GetDiscardedSingleCount();
    RCLCPP_INFO(logger, "=== Final People Found: %zu (discarded %zu single-detection candidates) ===",
                confirmed.size(), discarded);
    for (size_t i = 0; i < confirmed.size(); ++i) {
        RCLCPP_INFO(
            logger,
            "Person %zu: map=(%.3f, %.3f), detections=%d",
            i + 1, confirmed[i].x, confirmed[i].y, confirmed[i].count);
    }

    tracker_executor.cancel();
    if (tracker_thread.joinable()) {
        tracker_thread.join();
    }
    rclcpp::shutdown();
    return 0;
}