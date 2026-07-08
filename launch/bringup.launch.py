"""Launch all farmguard bot skeleton nodes."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(package="farmguard_bot", executable="system_controller_node"),
            Node(package="farmguard_bot", executable="navigation_node"),
            Node(package="farmguard_bot", executable="yolo_node"),
            Node(package="farmguard_bot", executable="ui_node"),
        ]
    )

