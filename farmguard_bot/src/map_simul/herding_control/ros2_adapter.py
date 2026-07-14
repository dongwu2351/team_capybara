from __future__ import annotations

import math

from .types import HunterOrder


def order_to_nav2_pose_stamped(order: HunterOrder, frame_id: str = "map"):
    """
    Convert a HunterOrder to geometry_msgs/PoseStamped when ROS 2 is available.
    This module imports ROS dependencies lazily, so the simulation works without ROS.
    """
    try:
        from geometry_msgs.msg import PoseStamped
    except ImportError as exc:
        raise RuntimeError(
            "geometry_msgs is not installed. Source your ROS 2 environment first."
        ) from exc

    message = PoseStamped()
    message.header.frame_id = frame_id
    message.pose.position.x = order.next_waypoint.x
    message.pose.position.y = order.next_waypoint.y
    message.pose.position.z = 0.0

    half = order.target_pose.yaw / 2.0
    message.pose.orientation.z = math.sin(half)
    message.pose.orientation.w = math.cos(half)
    return message
