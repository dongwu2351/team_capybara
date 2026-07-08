"""ROS2 system controller node skeleton."""

try:
    import rclpy
    from rclpy.node import Node
except ImportError:
    rclpy = None
    Node = object

from farmguard_bot.ros_bridge.state_manager import StateManager
from farmguard_bot.ros_bridge.topic_manager import TopicManager


class SystemControllerNode(Node):
    """Coordinate local robot state and peer robot alerts."""

    def __init__(self):
        super().__init__("system_controller_node")
        self.state_manager = StateManager()
        self.topic_manager = TopicManager()
        if hasattr(self, "get_logger"):
            self.get_logger().info("system_controller_node started")


def main(args=None):
    if rclpy is None:
        print("rclpy is not available.")
        return

    rclpy.init(args=args)
    node = SystemControllerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

