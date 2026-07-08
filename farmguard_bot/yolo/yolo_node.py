"""ROS2 YOLO detection node skeleton."""

try:
    import rclpy
    from rclpy.node import Node
except ImportError:
    rclpy = None
    Node = object

from farmguard_bot.yolo.camera_reader import CameraReader
from farmguard_bot.yolo.depth_estimator import DepthEstimator
from farmguard_bot.yolo.yolo_detector import YoloDetector


class YoloNode(Node):
    """Detect harmful animals from RGB images and estimate depth."""

    def __init__(self):
        super().__init__("yolo_node")
        self.camera_reader = CameraReader()
        self.detector = YoloDetector()
        self.depth_estimator = DepthEstimator()
        if hasattr(self, "get_logger"):
            self.get_logger().info("yolo_node started")


def main(args=None):
    if rclpy is None:
        print("rclpy is not available.")
        return

    rclpy.init(args=args)
    node = YoloNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

