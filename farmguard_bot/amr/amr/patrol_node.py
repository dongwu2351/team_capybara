#!/usr/bin/env python3
"""AMR waypoint 순찰, tracking 호출, docking 요청 상태머신 노드."""

import threading
import time

import rclpy
from geometry_msgs.msg import PointStamped
from nav2_simple_commander.robot_navigator import TaskResult
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

from turtlebot4_navigation.turtlebot4_navigator import (
    TurtleBot4Directions,
    TurtleBot4Navigator,
)

from amr.patrol_waypoints_config import (
    DETECTION_TOPIC,
    DOCK_DONE_TOPIC,
    DOCK_START_TOPIC,
    LAP_COUNT,
    ONE_LAP_WAYPOINTS,
    PATROL_SPEED_LIMIT_PERCENT,
    PATROL_START_TOPIC,
    REARM_CLEAR_SEC,
    ROBOT_NAMESPACE,
    TARGET_FRESH_TIMEOUT_SEC,
    TARGET_TOPIC,
    TRACKING_DONE_TOPIC,
    TRACKING_FAILED_TOPIC,
    TRACKING_START_TOPIC,
)


def mission_qos():                                        # 순찰/추적/docking 신호용 QoS 생성
    return QoSProfile(                                    # TRANSIENT_LOCAL로 마지막 미션 신호 보존
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        reliability=ReliabilityPolicy.RELIABLE,
    )


def turtlebot_direction(direction_name):                  # 설정 파일 방향 문자열을 TurtleBot4Directions로 변환
    return getattr(TurtleBot4Directions, direction_name)


def build_patrol_waypoints(navigator):                    # 한 바퀴 waypoint를 LAP_COUNT만큼 복제해 전체 경로 생성
    goal_pose_msgs = []

    for _ in range(LAP_COUNT):                            # 예: waypoint 5개 x 2바퀴 = PoseStamped 10개
        for position, direction_name in ONE_LAP_WAYPOINTS:
            pose = navigator.getPoseStamped(
                position,
                turtlebot_direction(direction_name),
            )
            goal_pose_msgs.append(pose)

    return goal_pose_msgs


def apply_patrol_speed_limit(navigator):                  # Nav2 waypoint 순찰 속도 제한 적용
    setter = getattr(navigator, "setSpeedLimit", None)

    if setter is None:
        navigator.warn(
            "setSpeedLimit() is not available. "
            "Nav2 controller parameters will control patrol speed."
        )
        return

    try:
        setter(PATROL_SPEED_LIMIT_PERCENT, percentage=True)
        navigator.info(
            f"Nav2 patrol speed limited to "
            f"{PATROL_SPEED_LIMIT_PERCENT:.0f}%."
        )
    except TypeError:
        setter(PATROL_SPEED_LIMIT_PERCENT, True)
        navigator.info(
            f"Nav2 patrol speed limited to "
            f"{PATROL_SPEED_LIMIT_PERCENT:.0f}%."
        )
    except Exception as exc:
        navigator.warn(f"Could not apply Nav2 speed limit: {exc}")


def cancel_navigation_and_wait(navigator):                # Nav2 waypoint action 취소 후 종료까지 대기
    navigator.cancelTask()

    timeout_start = time.monotonic()

    while (
        rclpy.ok()
        and not navigator.isTaskComplete()
        and time.monotonic() - timeout_start < 5.0
    ):
        time.sleep(0.05)


class PatrolSignalNode(Node):                             # 순찰 시작, YOLO 탐지, tracking/docking 완료 신호 처리 노드

    def __init__(self):                                   # 상태머신에 필요한 publisher/subscriber 초기화
        super().__init__("patrol_signal_node")

        self.patrol_started = False                       # amr_undock 완료 후 true로 바뀌는 순찰 시작 상태값
        self.animal_detected = False                      # YOLO가 현재 동물을 보고 있는지 저장
        self.detection_armed = True                       # 같은 target 중복 추적 방지용 재무장 상태값
        self.last_detection_false_time = time.monotonic() # detector false가 마지막으로 들어온 시간

        self.target_distance = None                       # YOLO target depth 최신성 확인용 값
        self.target_stamp = 0.0                           # YOLO target 메시지 최신성 확인용 시간

        self.tracking_done_received = False               # patrol_tracking 완료 수신 상태값
        self.tracking_failed_received = False             # patrol_tracking 실패 수신 상태값
        self.dock_done_received = False                   # amr_dock 완료 수신 상태값

        self.tracking_start_publisher = self.create_publisher(  # 탐지 후 tracking 접근 시작 요청 publisher
            Bool,
            TRACKING_START_TOPIC,
            mission_qos(),
        )
        self.dock_start_publisher = self.create_publisher(      # 순찰 성공 후 docking 요청 publisher
            Bool,
            DOCK_START_TOPIC,
            mission_qos(),
        )

        self.create_subscription(                         # undocking 완료 후 순찰 시작 신호 구독
            Bool,
            PATROL_START_TOPIC,
            self.start_callback,
            mission_qos(),
        )
        self.create_subscription(                         # YOLO 유해동물 탐지 상태 구독
            Bool,
            DETECTION_TOPIC,
            self.detection_callback,
            10,
        )
        self.create_subscription(                         # YOLO target depth 최신성 확인용 구독
            PointStamped,
            TARGET_TOPIC,
            self.target_callback,
            10,
        )
        self.create_subscription(                         # tracking 접근/퇴치 완료 신호 구독
            Bool,
            TRACKING_DONE_TOPIC,
            self.tracking_done_callback,
            mission_qos(),
        )
        self.create_subscription(                         # tracking 접근 실패 신호 구독
            Bool,
            TRACKING_FAILED_TOPIC,
            self.tracking_failed_callback,
            mission_qos(),
        )
        self.create_subscription(                         # docking 완료 신호 구독
            Bool,
            DOCK_DONE_TOPIC,
            self.dock_done_callback,
            mission_qos(),
        )

        self.get_logger().info(f"Waiting for patrol start: {PATROL_START_TOPIC}")
        self.get_logger().info(f"Watching detection: {DETECTION_TOPIC}")
        self.get_logger().info(f"Watching target: {TARGET_TOPIC}")
        self.get_logger().info(f"Waiting for tracking done: {TRACKING_DONE_TOPIC}")
        self.get_logger().info(f"Waiting for docking done: {DOCK_DONE_TOPIC}")

    def start_callback(self, msg):                        # /patrol_start=true 수신 처리
        if msg.data and not self.patrol_started:
            self.patrol_started = True
            self.get_logger().info(
                "patrol_start=true received. Patrol will start."
            )

    def detection_callback(self, msg):                    # /robot11/animal_detected 상태 저장
        now = time.monotonic()
        self.animal_detected = bool(msg.data)

        if not msg.data:
            self.last_detection_false_time = now

    def target_callback(self, msg):                       # target depth 최신성 확인용 정보 저장
        self.target_distance = float(msg.point.z)
        self.target_stamp = time.monotonic()

    def tracking_done_callback(self, msg):                # /tracking_done=true 수신 처리
        if msg.data:
            self.tracking_done_received = True
            self.get_logger().warn(
                "tracking_done=true received. Patrol will restart."
            )

    def tracking_failed_callback(self, msg):              # /tracking_failed=true 수신 처리
        if msg.data:
            self.tracking_failed_received = True
            self.get_logger().error(
                "tracking_failed=true received. Patrol restart is blocked."
            )

    def dock_done_callback(self, msg):                    # /dock_done=true 수신 처리
        if msg.data and not self.dock_done_received:
            self.dock_done_received = True
            self.get_logger().info(
                "dock_done=true received. Docking is complete."
            )

    def fresh_target_available(self):                     # 최근 YOLO target depth 사용 가능 여부
        return (
            self.target_distance is not None
            and time.monotonic() - self.target_stamp <= TARGET_FRESH_TIMEOUT_SEC
        )

    def update_rearm_state(self):                         # target이 사라진 뒤 일정 시간 지나면 재탐지 허용
        if self.detection_armed:
            return

        target_clear_long_enough = (
            not self.animal_detected
            and time.monotonic() - self.last_detection_false_time >= REARM_CLEAR_SEC
        )

        if target_clear_long_enough:
            self.detection_armed = True
            self.get_logger().info(
                "Detection re-armed after target disappeared."
            )

    def should_start_tracking(self):                      # 순찰 중 tracking 시작 조건 확인
        return (
            self.detection_armed
            and self.animal_detected
            and self.fresh_target_available()
        )

    def publish_tracking_start(self):                     # /tracking_start=true 발행
        self.tracking_done_received = False
        self.tracking_failed_received = False
        self.detection_armed = False

        msg = Bool()
        msg.data = True
        self.tracking_start_publisher.publish(msg)
        self.get_logger().warn(f"Published tracking start: {TRACKING_START_TOPIC}")

    def publish_dock_start(self):                         # /dock_start=true 발행
        self.dock_done_received = False

        msg = Bool()
        msg.data = True
        self.dock_start_publisher.publish(msg)
        self.get_logger().info(f"Published docking start: {DOCK_START_TOPIC}")


def wait_for_tracking_result(signal_node):                # patrol_tracking.py의 완료/실패 결과 대기
    while (
        rclpy.ok()
        and not signal_node.tracking_done_received
        and not signal_node.tracking_failed_received
    ):
        time.sleep(0.1)

    if signal_node.tracking_done_received:
        return "done"

    if signal_node.tracking_failed_received:
        return "failed"

    return "shutdown"


def execute_patrol_cycle(navigator, signal_node):         # 2바퀴 순찰 1회 수행, 탐지 시 tracking 요청 상태 반환
    goal_pose_msgs = build_patrol_waypoints(navigator)
    total_waypoints = len(goal_pose_msgs)

    apply_patrol_speed_limit(navigator)

    navigator.info(
        f"Starting a fresh patrol cycle: {LAP_COUNT} laps, "
        f"{total_waypoints} total waypoints."
    )
    navigator.warn("순찰 중...")
    navigator.followWaypoints(goal_pose_msgs)

    last_waypoint_index = -1

    while rclpy.ok() and not navigator.isTaskComplete():
        signal_node.update_rearm_state()

        if signal_node.should_start_tracking():           # 순찰 중 유해동물 탐지 시 waypoint action 취소
            navigator.warn(
                "Animal detected during patrol. "
                "Canceling Nav2 waypoint task."
            )
            navigator.warn("물체를 발견했습니다!")
            cancel_navigation_and_wait(navigator)
            return "detected"

        feedback = navigator.getFeedback()

        if feedback is not None:
            current_index = feedback.current_waypoint

            if current_index != last_waypoint_index:
                current_lap = (
                    current_index // len(ONE_LAP_WAYPOINTS)
                ) + 1
                waypoint_in_lap = (
                    current_index % len(ONE_LAP_WAYPOINTS)
                ) + 1

                navigator.info(
                    f"Lap {current_lap}/{LAP_COUNT}, "
                    f"waypoint {waypoint_in_lap}/"
                    f"{len(ONE_LAP_WAYPOINTS)}"
                )

                last_waypoint_index = current_index

        time.sleep(0.05)

    result = navigator.getResult()

    if result == TaskResult.SUCCEEDED:
        return "completed"

    if result == TaskResult.CANCELED:
        navigator.warn("Patrol was canceled without a valid detection event.")
        return "canceled"

    if result == TaskResult.FAILED:
        navigator.error("Patrol failed.")
        return "failed"

    navigator.error("Invalid navigation result.")
    return "invalid"


def main(args=None):                                      # 시작 대기 -> 순찰/추적 반복 -> 최종 docking 요청
    rclpy.init(args=args)

    signal_node = PatrolSignalNode()

    signal_executor = SingleThreadedExecutor()            # waypoint action 중에도 신호 콜백 처리 유지
    signal_executor.add_node(signal_node)

    signal_thread = threading.Thread(                     # 신호 노드 별도 spin thread
        target=signal_executor.spin,
        daemon=True,
    )
    signal_thread.start()

    navigator = None

    try:
        while rclpy.ok() and not signal_node.patrol_started:  # 1. /patrol_start=true 발행 대기
            time.sleep(0.1)

        if not rclpy.ok():
            return

        navigator = TurtleBot4Navigator(namespace=ROBOT_NAMESPACE)  # 2. Nav2/TurtleBot4 waypoint 제어 객체 생성
        navigator.waitUntilNav2Active()

        while rclpy.ok():                                  # 3. 탐지/추적 후 순찰을 waypoint 1부터 반복
            patrol_result = execute_patrol_cycle(navigator, signal_node)

            if patrol_result == "detected":
                signal_node.publish_tracking_start()
                tracking_result = wait_for_tracking_result(signal_node)

                if tracking_result == "done":
                    navigator.info(
                        "Tracking completed. Restarting two-lap patrol "
                        "from waypoint 1."
                    )
                    continue

                navigator.error(
                    f"Tracking ended abnormally: {tracking_result}. "
                    "Automatic patrol restart and docking are blocked."
                )
                return

            if patrol_result == "completed":
                navigator.info(
                    "Two full laps completed with no active detection event."
                )
                navigator.info("Requesting docking.")
                signal_node.publish_dock_start()

                while rclpy.ok() and not signal_node.dock_done_received:
                    time.sleep(0.1)

                if signal_node.dock_done_received:
                    navigator.info("Docking completed by amr_dock.")
                return

            navigator.error(
                f"Patrol ended abnormally: {patrol_result}. "
                "Automatic docking will not be attempted."
            )
            return

    except KeyboardInterrupt:                              # Ctrl+C 종료 처리
        if navigator is not None:
            navigator.warn("Keyboard interrupt received.")
            try:
                navigator.cancelTask()
            except Exception:
                pass

    except Exception as exc:                               # 예외 발생 시 task 취소 시도
        if navigator is not None:
            navigator.error(f"Unexpected error during patrol: {exc}")
            try:
                navigator.cancelTask()
            except Exception:
                pass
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
