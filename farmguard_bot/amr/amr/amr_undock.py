#!/usr/bin/env python3
"""시작 신호 수신 후 AMR 초기화와 undocking 수행 노드."""

import threading
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

from turtlebot4_navigation.turtlebot4_navigator import (
    TurtleBot4Directions,
    TurtleBot4Navigator,
)

from amr.patrol_waypoints_config import (
    INITIAL_POSE_DIRECTION,
    INITIAL_POSE_POSITION,
    PATROL_START_TOPIC,
    ROBOT_NAMESPACE,
    START_TOPIC,
)


def mission_qos():                                        # 미션 신호용 QoS 생성
    return QoSProfile(                                    # TRANSIENT_LOCAL로 마지막 true 신호 보존
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        reliability=ReliabilityPolicy.RELIABLE,
    )


def turtlebot_direction(direction_name):                  # 설정 파일 방향 문자열을 TurtleBot4Directions로 변환
    return getattr(TurtleBot4Directions, direction_name)


class AmrUndockNode(Node):                                # /undock_signal 대기 후 /patrol_start 발행 노드

    def __init__(self):                                   # publisher/subscriber 초기화
        super().__init__("amr_undock")

        self.start_received = False                       # 중복 true 신호에도 undock 1회만 수행하기 위한 상태값

        self.patrol_start_publisher = self.create_publisher(  # undocking 이후 순찰 시작 신호 publisher
            Bool,
            PATROL_START_TOPIC,
            mission_qos(),
        )

        self.start_subscription = self.create_subscription(    # 외부 시작 신호 /undock_signal 구독
            Bool,
            START_TOPIC,
            self.start_callback,
            10,
        )

        self.get_logger().info(f"Waiting for start signal: {START_TOPIC}")

    def start_callback(self, msg):                       # 최초 /undock_signal=true 수신 처리
        if msg.data and not self.start_received:
            self.start_received = True
            self.get_logger().info(
                "undock_signal=true received. Undocking will start."
            )

    def publish_patrol_start(self):                      # undocking 완료 후 /patrol_start=true 발행
        msg = Bool()
        msg.data = True
        self.patrol_start_publisher.publish(msg)
        self.get_logger().info(f"Published patrol start: {PATROL_START_TOPIC}")


def main(args=None):                                     # 시작 대기 -> Nav2 초기화 -> undock -> 순찰 시작 발행
    rclpy.init(args=args)

    signal_node = AmrUndockNode()

    signal_executor = SingleThreadedExecutor()           # blocking 작업 중에도 ROS topic 콜백 처리 유지
    signal_executor.add_node(signal_node)

    signal_thread = threading.Thread(                    # 신호 수신 노드 별도 spin thread
        target=signal_executor.spin,
        daemon=True,
    )
    signal_thread.start()

    navigator = None                                     # 예외 처리용 navigator 초기값

    try:
        while rclpy.ok() and not signal_node.start_received:  # 1. /undock_signal=true 대기
            time.sleep(0.1)

        if not rclpy.ok():
            return

        navigator = TurtleBot4Navigator(namespace=ROBOT_NAMESPACE)  # 2. AMR 제어 navigator 생성

        if not navigator.getDockedStatus():                # 3. 시작 전 dock 상태 보장
            navigator.info(
                "Robot is not docked. Docking before initialization."
            )
            navigator.dock()

        initial_pose = navigator.getPoseStamped(           # 4. Nav2 초기 위치 pose 생성
            INITIAL_POSE_POSITION,
            turtlebot_direction(INITIAL_POSE_DIRECTION),
        )
        navigator.setInitialPose(initial_pose)             # Nav2 초기 위치 설정
        navigator.waitUntilNav2Active()                    # Nav2 활성화 완료 대기

        navigator.info("Start signal received. Undocking robot.")
        navigator.undock()                                 # 5. undocking 수행

        signal_node.publish_patrol_start()                 # 6. patrol_node에 순찰 시작 가능 상태 알림

        while rclpy.ok():                                  # patrol_start 발행 후 노드 생존 유지
            time.sleep(0.2)

    except KeyboardInterrupt:                              # Ctrl+C 종료 처리
        if navigator is not None:
            navigator.warn("Keyboard interrupt received.")

    except Exception as exc:                               # 예외 발생 시 로그 출력
        if navigator is not None:
            navigator.error(f"Unexpected error during undocking: {exc}")
        else:
            signal_node.get_logger().error(
                f"Unexpected error before navigator startup: {exc}"
            )

    finally:                                               # executor/node 정리
        signal_executor.shutdown()
        signal_node.destroy_node()

        if navigator is not None:
            navigator.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
