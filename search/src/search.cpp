#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/pose.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "navigation/navigation.hpp"
#include <chrono>
#include <cmath>
#include <memory>
#include <thread>
#include <vector>

using namespace std::chrono_literals;

//msg for the robot converting yaw into quaternion
//GoToPose and SetInitialPose only takes a pose
geometry_msgs::msg::Pose::SharedPtr MakePose(double x, double y, double yaw){
    auto pose = std::make_shared<geometry_msgs::msg::Pose>();
    
    pose->position.x = x;
    pose->position.y = y;
    
    tf2::Quaternion q;
    q.setRPY(0,0,yaw);
    pose->orientation = tf2::toMsg(q);
    return pose;
}

int main(int argc, char ** argv){
    rclcpp::init(argc, argv);

    auto navigator = std::make_shared<Navigator>(true, false);
    auto logger = rclcpp::get_logger("search");

    navigator->SetInitialPose(MakePose(2.12, -21.17, 1.33));//initial robot pose
    navigator->WaitUntilNav2Active();

    //list of waypoints
    std::vector<geometry_msgs::msg::Pose::SharedPtr> waypoints = {
        MakePose(3, -.7, 0),
        MakePose(10, -2, 0)
    };

    int count = 1;
    for(auto & waypoint : waypoints){
        if(!rclcpp::ok()){
            break;
        }
        RCLCPP_INFO(logger, "Going to waypoint %d", count);

        //if Nav2 rejects goal, skip to the next point
        if(!navigator->GoToPose(waypoint)){
            RCLCPP_ERROR(logger, "Waypoint %d rejected, skipping", count);
            count++;
            continue;
        }

        //waitin for the drive to finish
        while(rclcpp::ok() && !navigator->IsTaskComplete()){ 
            std::this_thread::sleep_for(100ms);
        }

        //spin
        RCLCPP_INFO(logger, "Spinning");
        navigator->Spin(2*M_PI);
        //gota make sure it has some time to spin
        while(rclcpp::ok() && !navigator->IsTaskComplete()){
            std::this_thread::sleep_for(100ms);
        }

        count++;
    }
    
    //back to start
    RCLCPP_INFO(logger, "Returning to og pose");
    if(navigator->GoToPose(MakePose(2.12, -21.17, 1.33))){
        while(rclcpp::ok() && !navigator->IsTaskComplete()){
            std::this_thread::sleep_for(100ms);
        }
    }


    RCLCPP_INFO(logger, "Done");
    rclcpp::shutdown();
    return 0;

}
