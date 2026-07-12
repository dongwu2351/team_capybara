"""ROS2 status UI node skeleton."""

try:
    import rclpy
    from rclpy.node import Node
except ImportError:
    rclpy = None
    Node = object


class UiNode(Node):
    """Display or forward robot status in a later UI."""

    def __init__(self):
        super().__init__("ui_node")
        if hasattr(self, "get_logger"):
            self.get_logger().info("ui_node started")


def main(args=None):
    if rclpy is None:
        print("rclpy is not available.")
        return

    rclpy.init(args=args)
    node = UiNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

