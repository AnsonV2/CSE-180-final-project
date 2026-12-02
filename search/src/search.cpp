#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/pose.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "navigation/navigation.hpp"
#include <chrono>
#include <cmath>
#include <memory>
#include <thread>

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

    auto waypoint = MakePose(3, -.7, 0);//waypoint for Anson to go near 1st person to test CV

    RCLCPP_INFO(logger, "Going to waypoint");

    //if error, it skips and continues wot its doin
    if(!navigator->GoToPose(waypoint)){
        RCLCPP_ERROR(logger, "Error location");
        rclcpp::shutdown();
        return 1;
    }

    //waitin for the drive to finish
    while(rclcpp::ok() && !navigator->IsTaskComplete()){ 
        std::this_thread::sleep_for(100ms);
    }

    //spin
    RCLCPP_INFO(logger, "Spinning");
    navigator->Spin(2*M_PI);
    while(rclcpp::ok() && !navigator->IsTaskComplete()){
        std::this_thread::sleep_for(100ms);
    }

    RCLCPP_INFO(logger, "Done");
    rclcpp::shutdown();
    return 0;

}
