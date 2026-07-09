#!/usr/bin/env python3
"""순찰 완료 신호 수신 후 AMR docking 수행 노드."""

import threading
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

from turtlebot4_navigation.turtlebot4_navigator import TurtleBot4Navigator

from amr.patrol_waypoints_config import (
    DOCK_DONE_TOPIC,
    DOCK_START_TOPIC,
    ROBOT_NAMESPACE,
)


def mission_qos():                                        # docking 시작/완료 신호용 QoS 생성
    return QoSProfile(                                    # TRANSIENT_LOCAL로 마지막 dock 신호 보존
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        reliability=ReliabilityPolicy.RELIABLE,
    )


class AmrDockNode(Node):                                  # /dock_start 대기 후 /dock_done 발행 노드

    def __init__(self):                                   # publisher/subscriber 초기화
        super().__init__("amr_dock")

        self.dock_requested = False                       # 중복 true 신호에도 docking 1회만 수행하기 위한 상태값

        self.dock_done_publisher = self.create_publisher(  # docking 완료 후 patrol_node에 완료 신호 발행
            Bool,
            DOCK_DONE_TOPIC,
            mission_qos(),
        )

        self.dock_start_subscription = self.create_subscription(  # 순찰 성공 후 docking 요청 신호 구독
            Bool,
            DOCK_START_TOPIC,
            self.dock_start_callback,
            mission_qos(),
        )

        self.get_logger().info(f"Waiting for docking signal: {DOCK_START_TOPIC}")

    def dock_start_callback(self, msg):                   # 최초 /dock_start=true 수신 처리
        if msg.data and not self.dock_requested:
            self.dock_requested = True
            self.get_logger().info(
                "dock_start=true received. Docking will start."
            )

    def publish_dock_done(self):                          # docking 완료 후 /dock_done=true 발행
        msg = Bool()
        msg.data = True
        self.dock_done_publisher.publish(msg)
        self.get_logger().info(f"Published docking done: {DOCK_DONE_TOPIC}")


def main(args=None):                                      # docking 요청 대기 -> dock -> 완료 신호 발행
    rclpy.init(args=args)

    signal_node = AmrDockNode()

    signal_executor = SingleThreadedExecutor()            # docking 중에도 ROS topic 콜백 처리 유지
    signal_executor.add_node(signal_node)

    signal_thread = threading.Thread(                     # 신호 수신 노드 별도 spin thread
        target=signal_executor.spin,
        daemon=True,
    )
    signal_thread.start()

    navigator = None                                      # 예외 처리용 navigator 초기값

    try:
        while rclpy.ok() and not signal_node.dock_requested:  # 1. /dock_start=true 대기
            time.sleep(0.1)

        if not rclpy.ok():
            return

        navigator = TurtleBot4Navigator(namespace=ROBOT_NAMESPACE)  # 2. AMR docking 제어 navigator 생성

        navigator.info("Docking requested after successful patrol.")
        navigator.info("Starting docking.")
        navigator.dock()                                  # 3. follow_wait_true.py와 동일한 docking 수행
        navigator.info("Docking completed.")

        signal_node.publish_dock_done()                   # 4. patrol_node에 docking 완료 알림

        while rclpy.ok():                                 # dock_done 발행 후 통합 실행 종료 전까지 노드 생존 유지
            time.sleep(0.2)

    except KeyboardInterrupt:                             # Ctrl+C 종료 처리
        if navigator is not None:
            navigator.warn("Keyboard interrupt received.")

    except Exception as exc:                              # 예외 발생 시 로그 출력
        if navigator is not None:
            navigator.error(f"Unexpected error during docking: {exc}")
        else:
            signal_node.get_logger().error(
                f"Unexpected error before navigator startup: {exc}"
            )

    finally:                                              # executor/node 정리
        signal_executor.shutdown()
        signal_node.destroy_node()

        if navigator is not None:
            navigator.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
