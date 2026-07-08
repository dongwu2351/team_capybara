"""ROS2 navigation node skeleton."""

try:
    import rclpy
    from rclpy.node import Node
except ImportError:  # Allows simple Python imports outside a ROS environment.
    rclpy = None
    Node = object

from farmguard_bot.navigation.nav2_client import Nav2Client
from farmguard_bot.navigation.patrol_planner import PatrolPlanner


class NavigationNode(Node):
    """Move between patrol goals and detected target goals."""

    def __init__(self):
        super().__init__("navigation_node")
        self.nav2_client = Nav2Client()
        self.patrol_planner = PatrolPlanner()
        if hasattr(self, "get_logger"):
            self.get_logger().info("navigation_node started")


def main(args=None):
    if rclpy is None:
        print("rclpy is not available.")
        return

    rclpy.init(args=args)
    node = NavigationNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

