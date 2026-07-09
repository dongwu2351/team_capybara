#!/usr/bin/env python3
"""순찰 중 유해동물 탐지 감시와 순찰 취소 요청 노드."""

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

from amr.patrol_waypoints_config import (
    DETECTION_TOPIC,
    PATROL_CANCEL_TOPIC,
)


def mission_qos():                                        # 미션 취소 신호용 QoS 생성
    return QoSProfile(                                    # TRANSIENT_LOCAL로 마지막 cancel 신호 보존
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        reliability=ReliabilityPolicy.RELIABLE,
    )


class PatrolDetectionNode(Node):                          # /animal_detected를 /patrol_cancel로 변환하는 노드

    def __init__(self):                                   # 탐지 subscriber와 취소 publisher 초기화
        super().__init__("patrol_detection")

        self.animal_detected = False                      # 같은 탐지 이벤트 반복 publish 방지 상태값

        self.cancel_publisher = self.create_publisher(    # patrol_node가 구독하는 순찰 취소 publisher
            Bool,
            PATROL_CANCEL_TOPIC,
            mission_qos(),
        )

        self.detection_subscription = self.create_subscription(  # YOLO 또는 외부 탐지 결과 구독
            Bool,
            DETECTION_TOPIC,
            self.detection_callback,
            10,
        )

        self.get_logger().info(
            f"Waiting for detection signal: {DETECTION_TOPIC}"
        )

    def detection_callback(self, msg):                    # 최초 /animal_detected=true 수신 처리
        if msg.data and not self.animal_detected:
            self.animal_detected = True
            self.get_logger().warn(
                "animal_detected=true received. Canceling patrol."
            )
            self.publish_cancel()

    def publish_cancel(self):                             # /patrol_cancel=true 발행
        msg = Bool()
        msg.data = True
        self.cancel_publisher.publish(msg)
        self.get_logger().warn(
            f"Published patrol cancel request: {PATROL_CANCEL_TOPIC}"
        )


def main(args=None):                                      # patrol_detection 노드 실행
    rclpy.init(args=args)

    node = PatrolDetectionNode()
    try:
        rclpy.spin(node)                                  # /animal_detected 지속 감시
    except KeyboardInterrupt:                             # Ctrl+C 종료 처리
        node.get_logger().info("Keyboard interrupt received.")
    finally:                                              # node/rclpy 정리
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
