#!/usr/bin/env python3
"""유해동물 탐지 후 target 접근과 퇴치 완료 판정 노드."""

import threading
import time

import rclpy
from geometry_msgs.msg import PointStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

from amr.patrol_waypoints_config import (
    ALIGN_CENTER_TOLERANCE,
    ALIGN_KP,
    ALIGN_MAX_ANGULAR_SPEED,
    ALIGN_MIN_ANGULAR_SPEED,
    ALIGN_STABLE_FRAMES,
    ALIGN_TIMEOUT_SEC,
    CMD_VEL_TOPIC,
    DEPTH_LOCK_MAX_M,
    DEPTH_LOCK_MIN_M,
    DETECTION_TOPIC,
    ODOM_TIMEOUT_SEC,
    ODOM_TOPIC,
    PRE_LEFT_ANGULAR_SPEED,
    PRE_LEFT_DURATION_SEC,
    STOP_DISTANCE_M,
    STRAIGHT_SPEED_MPS,
    STRAIGHT_TIMEOUT_MARGIN_SEC,
    TARGET_CLEAR_CONFIRM_SEC,
    TARGET_TOPIC,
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


class PatrolTrackingNode(Node):                           # /tracking_start 수신 후 접근과 퇴치 완료 판정 담당 노드

    def __init__(self):                                   # tracking용 pub/sub과 target 상태값 초기화
        super().__init__("patrol_tracking")

        self.tracking_requested = False                   # patrol_node가 tracking 시작을 요청한 상태값
        self.tracking_running = False                     # 접근/퇴치 판정 진행 중 중복 시작 방지 상태값

        self.animal_detected = False                      # YOLO가 현재 동물을 보고 있는지 저장
        self.target_error = 0.0                           # 화면 중심 대비 target x 오차
        self.target_distance = None                       # 보정된 target depth
        self.target_stamp = 0.0                           # target 정보 최신성 확인용 시간

        self.odom_x = None                                # 현재 odom x 위치
        self.odom_y = None                                # 현재 odom y 위치
        self.odom_stamp = 0.0                             # odom 정보 최신성 확인용 시간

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
        self.tracking_failed_pub = self.create_publisher(  # 접근 실패 신호 publisher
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
        self.create_subscription(                         # 고정 depth 직진 접근 거리 계산용 odom 구독
            Odometry,
            ODOM_TOPIC,
            self.odom_callback,
            10,
        )

        self.get_logger().info(f"Waiting for tracking start: {TRACKING_START_TOPIC}")
        self.get_logger().info(f"Watching detection: {DETECTION_TOPIC}")
        self.get_logger().info(f"Watching target: {TARGET_TOPIC}")
        self.get_logger().info(f"Watching odometry: {ODOM_TOPIC}")
        self.get_logger().info(f"Publishing cmd_vel: {CMD_VEL_TOPIC}")

    def tracking_start_callback(self, msg):               # /tracking_start=true 수신 처리
        if msg.data and not self.tracking_running:
            self.tracking_requested = True
            self.get_logger().warn(
                "tracking_start=true received. Tracking approach will start."
            )

    def detection_callback(self, msg):                    # /robot11/animal_detected 상태 저장
        self.animal_detected = bool(msg.data)

    def target_callback(self, msg):                       # target 중심 오차와 depth 저장
        self.target_error = float(msg.point.x)
        self.target_distance = float(msg.point.z)
        self.target_stamp = time.monotonic()

    def odom_callback(self, msg):                         # odom 현재 위치 저장
        self.odom_x = float(msg.pose.pose.position.x)
        self.odom_y = float(msg.pose.pose.position.y)
        self.odom_stamp = time.monotonic()

    def fresh_target_available(self):                     # 최근 target 정보 사용 가능 여부
        return (
            self.target_distance is not None
            and time.monotonic() - self.target_stamp <= 0.7
        )

    def fresh_odom_available(self):                       # 최근 odom 정보 사용 가능 여부
        return (
            self.odom_x is not None
            and self.odom_y is not None
            and time.monotonic() - self.odom_stamp <= ODOM_TIMEOUT_SEC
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


def run_fixed_depth_approach(node):                       # target 정렬 -> 첫 depth 고정 -> odom 기준 직진 접근
    node.get_logger().warn("Fixed-depth approach started.")

    correction_start = time.monotonic()                   # Nav2 취소 직후 시야 가장자리 보정
    while (
        rclpy.ok()
        and time.monotonic() - correction_start < PRE_LEFT_DURATION_SEC
    ):
        node.publish_twist(angular_z=PRE_LEFT_ANGULAR_SPEED)
        time.sleep(0.05)

    node.stop_robot()
    time.sleep(0.15)

    stable_count = 0                                      # target 중심 정렬 연속 성공 횟수
    align_start = time.monotonic()
    locked_depth = None

    while rclpy.ok():                                     # target이 중앙에 안정될 때까지 정렬
        if time.monotonic() - align_start >= ALIGN_TIMEOUT_SEC:
            node.stop_robot()
            node.get_logger().error("Center alignment timeout.")
            return False

        if not node.fresh_target_available():
            stable_count = 0
            node.publish_twist(angular_z=ALIGN_MIN_ANGULAR_SPEED)
            time.sleep(0.05)
            continue

        error = node.target_error
        distance = node.target_distance

        if abs(error) <= ALIGN_CENTER_TOLERANCE:
            stable_count += 1
            node.stop_robot()

            node.get_logger().info(
                f"Center stable {stable_count}/{ALIGN_STABLE_FRAMES}, "
                f"depth={distance:.3f}m, error={error:+.3f}"
            )

            if (
                stable_count >= ALIGN_STABLE_FRAMES
                and DEPTH_LOCK_MIN_M <= distance <= DEPTH_LOCK_MAX_M
            ):
                locked_depth = float(distance)            # 중앙 정렬 순간의 첫 depth만 고정
                break
        else:
            stable_count = 0
            angular = -ALIGN_KP * error
            angular = max(
                -ALIGN_MAX_ANGULAR_SPEED,
                min(ALIGN_MAX_ANGULAR_SPEED, angular),
            )

            if 0.0 < abs(angular) < ALIGN_MIN_ANGULAR_SPEED:
                angular = (
                    ALIGN_MIN_ANGULAR_SPEED
                    if angular > 0.0
                    else -ALIGN_MIN_ANGULAR_SPEED
                )

            node.publish_twist(angular_z=angular)

        time.sleep(0.05)

    node.stop_robot()

    travel_distance = max(0.0, locked_depth - STOP_DISTANCE_M)
    node.get_logger().warn(
        f"Depth locked once: {locked_depth:.3f}m. "
        f"Straight travel={travel_distance:.3f}m."
    )

    if travel_distance <= 0.01:
        node.get_logger().warn("Already within stop distance.")
        return True

    odom_wait_start = time.monotonic()                    # 직진 접근 전 odom 준비 대기
    while rclpy.ok() and not node.fresh_odom_available():
        node.stop_robot()

        if time.monotonic() - odom_wait_start > 3.0:
            node.get_logger().error("Odometry is not available.")
            return False

        time.sleep(0.05)

    start_x = node.odom_x
    start_y = node.odom_y
    straight_timeout = (
        travel_distance / STRAIGHT_SPEED_MPS
        + STRAIGHT_TIMEOUT_MARGIN_SEC
    )
    straight_start = time.monotonic()
    last_log_time = 0.0

    while rclpy.ok():                                     # depth를 다시 보지 않고 odom 기준 직진
        if not node.fresh_odom_available():
            node.stop_robot()
            node.get_logger().error(
                "Odometry became stale during straight drive."
            )
            return False

        dx = node.odom_x - start_x
        dy = node.odom_y - start_y
        moved = (dx * dx + dy * dy) ** 0.5
        remaining = travel_distance - moved

        if remaining <= 0.0:
            node.stop_robot()
            node.get_logger().warn(
                f"Straight approach complete: moved={moved:.3f}m, "
                f"locked_depth={locked_depth:.3f}m."
            )
            return True

        if time.monotonic() - straight_start >= straight_timeout:
            node.stop_robot()
            node.get_logger().error("Straight approach timeout.")
            return False

        speed = STRAIGHT_SPEED_MPS
        if remaining < 0.10:
            speed = max(0.035, STRAIGHT_SPEED_MPS * 0.55)

        node.publish_twist(linear_x=speed)

        now = time.monotonic()
        if now - last_log_time >= 0.5:
            last_log_time = now
            node.get_logger().info(
                f"straight moved={moved:.3f}m, "
                f"remaining={remaining:.3f}m, speed={speed:.3f}m/s"
            )

        time.sleep(0.05)

    node.stop_robot()
    return False


def wait_until_target_cleared(node):                      # target이 화면에서 사라진 상태 유지 시 퇴치 완료 판정
    node.get_logger().warn(
        f"Waiting until target disappears for "
        f"{TARGET_CLEAR_CONFIRM_SEC:.1f} seconds."
    )

    clear_start = None

    while rclpy.ok():
        node.stop_robot()
        now = time.monotonic()

        if not node.animal_detected:
            if clear_start is None:
                clear_start = now
                node.get_logger().info("Target disappeared. Clear timer started.")

            clear_elapsed = now - clear_start
            if clear_elapsed >= TARGET_CLEAR_CONFIRM_SEC:
                node.get_logger().warn(
                    "Target clear confirmed. Patrol can restart from waypoint 1."
                )
                return True
        else:
            if clear_start is not None:
                node.get_logger().info(
                    "Target detected again. Clear timer reset."
                )
            clear_start = None

        time.sleep(0.1)

    return False


def main(args=None):                                      # tracking 요청 대기 -> 접근 -> 퇴치 확인 -> 결과 발행
    rclpy.init(args=args)

    node = PatrolTrackingNode()

    executor = SingleThreadedExecutor()                   # 접근 중에도 target/detection/odom 콜백 처리 유지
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
                approach_success = run_fixed_depth_approach(node)
                clear_success = False

                if approach_success:
                    clear_success = wait_until_target_cleared(node)

                if approach_success and clear_success:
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
