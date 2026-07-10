#!/usr/bin/env python3
"""유해동물 탐지 후 지속 추적, 접근, 재탐색, 퇴치 완료 판정 노드."""

import threading
import time

import rclpy
from geometry_msgs.msg import PointStamped, Twist
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

from amr.patrol_waypoints_config import (
    CMD_VEL_TOPIC,
    DETECTION_TOPIC,
    SEARCH_ANGULAR_SPEED,
    SEARCH_FULL_TURN_SEC,
    STATIONARY_DISTANCE_EPS,
    STATIONARY_ERROR_EPS,
    STATIONARY_TIMEOUT_SEC,
    STOP_DISTANCE_M,
    TARGET_FRESH_TIMEOUT_SEC,
    TARGET_TOPIC,
    TRACK_KP,
    TRACK_LINEAR_SPEED,
    TRACK_MAX_ANGULAR_SPEED,
    TRACK_MIN_ANGULAR_SPEED,
    TRACK_SLOWDOWN_MARGIN_M,
    TRACKING_DONE_TOPIC,
    TRACKING_FAILED_TOPIC,
    TRACKING_START_TOPIC,
)


def mission_qos():                                        # tracking 시작/완료 신호용 QoS 생성
    return QoSProfile(                                    # TRANSIENT_LOCAL로 마지막 tracking 신호 보존
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        reliability=ReliabilityPolicy.RELIABLE,
    )


class PatrolTrackingNode(Node):                           # /tracking_start 수신 후 target 추적과 퇴치 판정 담당 노드

    def __init__(self):                                   # tracking용 pub/sub과 target 상태값 초기화
        super().__init__("patrol_tracking")

        self.tracking_requested = False                   # patrol_node가 tracking 시작을 요청한 상태값
        self.tracking_running = False                     # 접근/퇴치 판정 진행 중 중복 시작 방지 상태값

        self.animal_detected = False                      # YOLO가 현재 동물을 보고 있는지 저장
        self.target_error = 0.0                           # 화면 중심 대비 target x 오차
        self.target_distance = None                       # 보정된 target depth
        self.target_stamp = 0.0                           # target 정보 최신성 확인용 시간

        self.cmd_vel_pub = self.create_publisher(         # tracking 접근용 직접 속도 명령 publisher
            Twist,
            CMD_VEL_TOPIC,
            10,
        )
        self.tracking_done_pub = self.create_publisher(   # 접근 + 퇴치 완료 신호 publisher
            Bool,
            TRACKING_DONE_TOPIC,
            mission_qos(),
        )
        self.tracking_failed_pub = self.create_publisher(  # tracking 실패 신호 publisher
            Bool,
            TRACKING_FAILED_TOPIC,
            mission_qos(),
        )

        self.create_subscription(                         # patrol_node의 tracking 시작 요청 구독
            Bool,
            TRACKING_START_TOPIC,
            self.tracking_start_callback,
            mission_qos(),
        )
        self.create_subscription(                         # YOLO 탐지 상태 구독
            Bool,
            DETECTION_TOPIC,
            self.detection_callback,
            10,
        )
        self.create_subscription(                         # YOLO target 중심 오차와 depth 구독
            PointStamped,
            TARGET_TOPIC,
            self.target_callback,
            10,
        )

        self.get_logger().info(f"Waiting for tracking start: {TRACKING_START_TOPIC}")
        self.get_logger().info(f"Watching detection: {DETECTION_TOPIC}")
        self.get_logger().info(f"Watching target: {TARGET_TOPIC}")
        self.get_logger().info(f"Publishing cmd_vel: {CMD_VEL_TOPIC}")

    def tracking_start_callback(self, msg):               # /tracking_start=true 수신 처리
        if msg.data and not self.tracking_running:
            self.tracking_requested = True
            self.get_logger().warn(
                "tracking_start=true received. Tracking chase will start."
            )

    def detection_callback(self, msg):                    # /robot11/animal_detected 상태 저장
        self.animal_detected = bool(msg.data)

    def target_callback(self, msg):                       # target 중심 오차와 depth 저장
        self.target_error = float(msg.point.x)
        self.target_distance = float(msg.point.z)
        self.target_stamp = time.monotonic()

    def fresh_target_available(self):                     # 최근 target 정보 사용 가능 여부
        return (
            self.target_distance is not None
            and time.monotonic() - self.target_stamp <= TARGET_FRESH_TIMEOUT_SEC
        )

    def publish_twist(self, linear_x=0.0, angular_z=0.0):  # tracking 접근용 속도 명령 발행
        cmd = Twist()
        cmd.linear.x = float(linear_x)
        cmd.angular.z = float(angular_z)
        self.cmd_vel_pub.publish(cmd)

    def stop_robot(self):                                 # AMR 정지 명령 발행
        self.cmd_vel_pub.publish(Twist())

    def publish_tracking_done(self):                      # /tracking_done=true 발행
        msg = Bool()
        msg.data = True
        self.tracking_done_pub.publish(msg)
        self.get_logger().warn(f"Published tracking done: {TRACKING_DONE_TOPIC}")

    def publish_tracking_failed(self):                    # /tracking_failed=true 발행
        msg = Bool()
        msg.data = True
        self.tracking_failed_pub.publish(msg)
        self.get_logger().error(
            f"Published tracking failed: {TRACKING_FAILED_TOPIC}"
        )


def clamp_angular(angular):                               # 최소/최대 회전 속도 제한
    angular = max(
        -TRACK_MAX_ANGULAR_SPEED,
        min(TRACK_MAX_ANGULAR_SPEED, angular),
    )

    if 0.0 < abs(angular) < TRACK_MIN_ANGULAR_SPEED:
        angular = (
            TRACK_MIN_ANGULAR_SPEED
            if angular > 0.0
            else -TRACK_MIN_ANGULAR_SPEED
        )

    return angular


def run_tracking_chase(node):                             # target을 잃거나 정지 판정될 때까지 지속 추적
    node.get_logger().warn("Tracking chase started.")
    node.get_logger().warn("물체로 이동 중...")
    node.get_logger().warn("퇴치 중...")

    last_error = None                                     # target 소실 시 마지막 방향 재탐색용 오차
    stable_ref_error = None                               # 움직임 없음 판정 기준 좌우 오차
    stable_ref_distance = None                            # 움직임 없음 판정 기준 거리
    stationary_since = time.monotonic()                   # 움직임 없음 시작 시간
    arrived_logged = False                                # 도착 로그 중복 방지

    search_start = None                                   # 재탐색 회전 시작 시간
    search_angular = 0.0                                  # 재탐색 회전 방향

    while rclpy.ok():
        now = time.monotonic()

        if node.fresh_target_available():
            search_start = None

            error = node.target_error
            distance = node.target_distance
            last_error = error

            if (
                stable_ref_error is None
                or abs(error - stable_ref_error) > STATIONARY_ERROR_EPS
                or abs(distance - stable_ref_distance) > STATIONARY_DISTANCE_EPS
            ):
                stable_ref_error = error
                stable_ref_distance = distance
                stationary_since = now
            elif now - stationary_since >= STATIONARY_TIMEOUT_SEC:
                node.stop_robot()
                node.get_logger().warn(
                    f"물체가 {STATIONARY_TIMEOUT_SEC:.0f}초 이상 움직이지 않았습니다."
                )
                node.get_logger().warn("퇴치 완료. 순찰을 재개합니다.")
                return True

            angular = clamp_angular(-TRACK_KP * error)

            if distance <= STOP_DISTANCE_M:
                linear = 0.0

                if not arrived_logged:
                    arrived_logged = True
                    node.get_logger().warn("물체 도착.")
            else:
                remaining = distance - STOP_DISTANCE_M
                linear = TRACK_LINEAR_SPEED

                if remaining < TRACK_SLOWDOWN_MARGIN_M:
                    linear = max(0.035, TRACK_LINEAR_SPEED * 0.55)

            node.publish_twist(linear_x=linear, angular_z=angular)
        else:
            if search_start is None:
                search_start = now
                search_angular = (
                    -SEARCH_ANGULAR_SPEED
                    if (last_error is not None and last_error > 0)
                    else SEARCH_ANGULAR_SPEED
                )
                node.get_logger().warn(
                    "대상을 놓쳤습니다. 마지막 방향으로 회전하며 재탐색합니다."
                )

            if now - search_start >= SEARCH_FULL_TURN_SEC:
                node.stop_robot()
                node.get_logger().warn("한 바퀴를 돌아도 대상을 찾지 못했습니다.")
                node.get_logger().warn("퇴치 완료. 순찰을 재개합니다.")
                return True

            node.publish_twist(angular_z=search_angular)

        time.sleep(0.05)

    node.stop_robot()
    return False


def main(args=None):                                      # tracking 요청 대기 -> 추적/퇴치 -> 결과 발행
    rclpy.init(args=args)

    node = PatrolTrackingNode()

    executor = SingleThreadedExecutor()                   # tracking 중에도 target/detection 콜백 처리 유지
    executor.add_node(node)

    spin_thread = threading.Thread(                       # tracking node 별도 spin thread
        target=executor.spin,
        daemon=True,
    )
    spin_thread.start()

    try:
        while rclpy.ok():
            while rclpy.ok() and not node.tracking_requested:
                time.sleep(0.1)

            if not rclpy.ok():
                break

            node.tracking_requested = False
            node.tracking_running = True

            try:
                if run_tracking_chase(node):
                    node.publish_tracking_done()
                else:
                    node.publish_tracking_failed()
            finally:
                node.stop_robot()
                node.tracking_running = False

    except KeyboardInterrupt:                             # Ctrl+C 종료 처리
        node.get_logger().info("Keyboard interrupt received.")

    finally:                                              # executor/node 정리
        node.stop_robot()
        executor.shutdown()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
