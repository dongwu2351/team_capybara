#!/usr/bin/env python3

import threading
import time
from enum import Enum, auto

import rclpy
from geometry_msgs.msg import PointStamped, Twist
from nav_msgs.msg import Odometry
from nav2_simple_commander.robot_navigator import TaskResult
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool

from turtlebot4_navigation.turtlebot4_navigator import (
    TurtleBot4Directions,
    TurtleBot4Navigator,
)


# =========================================================
# Robot / topic settings
# =========================================================

ROBOT_NAMESPACE = '/robot11'

START_TOPIC = '/undock_signal'
DETECTION_TOPIC = f'{ROBOT_NAMESPACE}/animal_detected'
TARGET_TOPIC = f'{ROBOT_NAMESPACE}/yolo/animal_target'
CMD_VEL_TOPIC = f'{ROBOT_NAMESPACE}/cmd_vel'
ODOM_TOPIC = f'{ROBOT_NAMESPACE}/odom'

INITIAL_POSE_POSITION = [0.01, 0.01]
INITIAL_POSE_DIRECTION = TurtleBot4Directions.NORTH

LAP_COUNT = 2

ONE_LAP_WAYPOINTS = [
    (
        [-0.0117089684844017, -1.4223928356170654],
        TurtleBot4Directions.EAST,
    ),
    (
        [-0.4308968484401703, -1.6823928356170654],
        TurtleBot4Directions.SOUTH,
    ),
    (
        [-1.4817089684844017, -1.2423928356170654],
        TurtleBot4Directions.WEST,
    ),
    (
        [-1.009095549583435, -0.40335115790367126],
        TurtleBot4Directions.SOUTH,
    ),
    (
        [-0.18457950592041016, -0.0022827732563019],
        TurtleBot4Directions.NORTH,
    ),
]


# =========================================================
# Tracking-style first-depth straight approach settings
# =========================================================

STOP_DISTANCE_M = 0.9

# Nav2 취소 직후, 우회전 관성/시야 가장자리 문제를 줄이기 위해
# 먼저 짧게 왼쪽으로 되돌린다. ROS에서 +angular.z는 좌회전이다.
PRE_LEFT_ANGULAR_SPEED = 0.08
PRE_LEFT_DURATION_SEC = 0.45

# 이후 대상이 중앙에 안정적으로 들어올 때까지만 정렬한다.
ALIGN_KP = 0.25
ALIGN_MAX_ANGULAR_SPEED = 0.12
ALIGN_MIN_ANGULAR_SPEED = 0.04
ALIGN_CENTER_TOLERANCE = 0.14
ALIGN_STABLE_FRAMES = 3
ALIGN_TIMEOUT_SEC = 12.0

# 중앙 정렬이 완료된 순간의 첫 유효 Depth를 한 번만 고정한다.
DEPTH_LOCK_MIN_M = 0.20
DEPTH_LOCK_MAX_M = 4.00

# Depth 고정 후에는 검출이 끊겨도 좌우 추적하지 않고 직진한다.
STRAIGHT_SPEED_MPS = 0.07
STRAIGHT_TIMEOUT_MARGIN_SEC = 8.0
ODOM_TIMEOUT_SEC = 1.0

# Nav2 순찰 속도 제한. 회전과 직선 속도를 함께 낮춘다.
# BasicNavigator.setSpeedLimit()가 제공되는 환경에서 적용된다.
PATROL_SPEED_LIMIT_PERCENT = 35.0

HOLD_TIME_SEC = 10.0

# 이벤트 처리 뒤 같은 대상을 즉시 다시 잡지 않도록 함
REARM_CLEAR_SEC = 2.0


class MissionState(Enum):
    WAIT_START = auto()
    PATROL = auto()
    APPROACH = auto()
    HOLD = auto()
    FINISHED = auto()


class MissionSignalNode(Node):
    def __init__(self):
        super().__init__('mission_signal_node')

        self.start_received = False
        self.animal_detected = False

        self.target_error = 0.0
        self.target_distance = None
        self.target_stamp = 0.0

        self.odom_x = None
        self.odom_y = None
        self.odom_stamp = 0.0

        self.last_detection_false_time = time.monotonic()
        self.detection_armed = True

        self.cmd_vel_pub = self.create_publisher(
            Twist,
            CMD_VEL_TOPIC,
            10,
        )

        self.create_subscription(
            Bool,
            START_TOPIC,
            self.start_callback,
            10,
        )
        self.create_subscription(
            Bool,
            DETECTION_TOPIC,
            self.detection_callback,
            10,
        )
        self.create_subscription(
            PointStamped,
            TARGET_TOPIC,
            self.target_callback,
            10,
        )
        self.create_subscription(
            Odometry,
            ODOM_TOPIC,
            self.odom_callback,
            10,
        )

        self.get_logger().info(
            f'Waiting for start: {START_TOPIC}'
        )
        self.get_logger().info(
            f'Watching detection: {DETECTION_TOPIC}'
        )
        self.get_logger().info(
            f'Watching target: {TARGET_TOPIC}'
        )
        self.get_logger().info(
            f'Publishing motion command: {CMD_VEL_TOPIC}'
        )
        self.get_logger().info(
            f'Watching odometry: {ODOM_TOPIC}'
        )

    def start_callback(self, msg):
        if msg.data and not self.start_received:
            self.start_received = True
            self.get_logger().warn(
                'Start signal received.'
            )

    def detection_callback(self, msg):
        now = time.monotonic()

        if msg.data:
            self.animal_detected = True
        else:
            self.animal_detected = False
            self.last_detection_false_time = now

    def target_callback(self, msg):
        self.target_error = float(msg.point.x)
        self.target_distance = float(msg.point.z)
        self.target_stamp = time.monotonic()

    def odom_callback(self, msg):
        self.odom_x = float(msg.pose.pose.position.x)
        self.odom_y = float(msg.pose.pose.position.y)
        self.odom_stamp = time.monotonic()

    def fresh_target_available(self):
        return (
            self.target_distance is not None
            and time.monotonic() - self.target_stamp <= 0.7
        )

    def fresh_odom_available(self):
        return (
            self.odom_x is not None
            and self.odom_y is not None
            and time.monotonic() - self.odom_stamp <= ODOM_TIMEOUT_SEC
        )

    def stop_robot(self):
        self.cmd_vel_pub.publish(Twist())

    def publish_twist(self, linear_x=0.0, angular_z=0.0):
        cmd = Twist()
        cmd.linear.x = float(linear_x)
        cmd.angular.z = float(angular_z)
        self.cmd_vel_pub.publish(cmd)

    def update_rearm_state(self):
        if self.detection_armed:
            return

        target_clear_long_enough = (
            not self.animal_detected
            and (
                time.monotonic()
                - self.last_detection_false_time
                >= REARM_CLEAR_SEC
            )
        )

        if target_clear_long_enough:
            self.detection_armed = True
            self.get_logger().info(
                'Detection re-armed after target disappeared.'
            )


def apply_patrol_speed_limit(navigator):
    """Nav2 waypoint 주행 속도를 낮춰 waypoint 사이 회전을 천천히 한다."""
    setter = getattr(navigator, 'setSpeedLimit', None)

    if setter is None:
        navigator.warn(
            'setSpeedLimit() is not available. '
            'Nav2 controller parameters will control patrol rotation speed.'
        )
        return

    try:
        setter(PATROL_SPEED_LIMIT_PERCENT, percentage=True)
        navigator.info(
            f'Nav2 patrol speed limited to '
            f'{PATROL_SPEED_LIMIT_PERCENT:.0f}%.'
        )
    except TypeError:
        # 일부 버전은 두 번째 인자를 위치 인자로만 받는다.
        setter(PATROL_SPEED_LIMIT_PERCENT, True)
        navigator.info(
            f'Nav2 patrol speed limited to '
            f'{PATROL_SPEED_LIMIT_PERCENT:.0f}%.'
        )
    except Exception as exc:
        navigator.warn(
            f'Could not apply Nav2 speed limit: {exc}'
        )


def create_patrol_goals(navigator):
    goals = []

    for _ in range(LAP_COUNT):
        for position, direction in ONE_LAP_WAYPOINTS:
            goals.append(
                navigator.getPoseStamped(
                    position,
                    direction,
                )
            )

    return goals


def cancel_navigation_and_wait(navigator):
    navigator.cancelTask()

    timeout_start = time.monotonic()

    while (
        rclpy.ok()
        and not navigator.isTaskComplete()
        and time.monotonic() - timeout_start < 5.0
    ):
        time.sleep(0.05)


def run_fixed_depth_approach(signal_node):
    signal_node.get_logger().warn(
        'Fixed-depth approach started.'
    )

    # -------------------------------------------------
    # 1. Nav2 우회전 직후 시야 가장자리 보정: 짧게 좌회전
    # -------------------------------------------------
    signal_node.get_logger().info(
        f'Pre-correction: turning left for '
        f'{PRE_LEFT_DURATION_SEC:.2f}s.'
    )

    correction_start = time.monotonic()
    while (
        rclpy.ok()
        and time.monotonic() - correction_start
        < PRE_LEFT_DURATION_SEC
    ):
        signal_node.publish_twist(
            angular_z=PRE_LEFT_ANGULAR_SPEED
        )
        time.sleep(0.05)

    signal_node.stop_robot()
    time.sleep(0.15)

    # -------------------------------------------------
    # 2. 대상이 다시 잡히고 중앙에서 안정될 때까지만 정렬
    # -------------------------------------------------
    signal_node.get_logger().info(
        'Waiting for stable centered detection.'
    )

    stable_count = 0
    align_start = time.monotonic()
    locked_depth = None

    while rclpy.ok():
        if time.monotonic() - align_start >= ALIGN_TIMEOUT_SEC:
            signal_node.stop_robot()
            signal_node.get_logger().error(
                'Center alignment timeout.'
            )
            return False

        if not signal_node.fresh_target_available():
            # 검출이 잠시 끊기면 천천히 좌회전하며 재탐색
            stable_count = 0
            signal_node.publish_twist(
                angular_z=ALIGN_MIN_ANGULAR_SPEED
            )
            time.sleep(0.05)
            continue

        error = signal_node.target_error
        distance = signal_node.target_distance

        if abs(error) <= ALIGN_CENTER_TOLERANCE:
            stable_count += 1
            signal_node.stop_robot()

            signal_node.get_logger().info(
                f'Center stable {stable_count}/'
                f'{ALIGN_STABLE_FRAMES}, '
                f'depth={distance:.3f}m, '
                f'error={error:+.3f}'
            )

            if (
                stable_count >= ALIGN_STABLE_FRAMES
                and DEPTH_LOCK_MIN_M
                <= distance
                <= DEPTH_LOCK_MAX_M
            ):
                # 중앙 정렬 완료 후 첫 유효 Depth를 딱 한 번 고정
                locked_depth = float(distance)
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

            signal_node.publish_twist(
                angular_z=angular
            )

        time.sleep(0.05)

    signal_node.stop_robot()

    # -------------------------------------------------
    # 3. 고정된 첫 Depth로 필요한 직진 거리 계산
    # -------------------------------------------------
    travel_distance = max(
        0.0,
        locked_depth - STOP_DISTANCE_M,
    )

    signal_node.get_logger().warn(
        f'Depth locked once: {locked_depth:.3f}m. '
        f'Straight travel={travel_distance:.3f}m.'
    )

    if travel_distance <= 0.01:
        signal_node.get_logger().warn(
            'Already within stop distance.'
        )
        return True

    # -------------------------------------------------
    # 4. 이후 검출/Depth를 무시하고 odom 기준으로 직진
    # -------------------------------------------------
    odom_wait_start = time.monotonic()
    while (
        rclpy.ok()
        and not signal_node.fresh_odom_available()
    ):
        signal_node.stop_robot()

        if time.monotonic() - odom_wait_start > 3.0:
            signal_node.get_logger().error(
                'Odometry is not available.'
            )
            return False

        time.sleep(0.05)

    start_x = signal_node.odom_x
    start_y = signal_node.odom_y

    expected_time = travel_distance / STRAIGHT_SPEED_MPS
    straight_timeout = (
        expected_time + STRAIGHT_TIMEOUT_MARGIN_SEC
    )
    straight_start = time.monotonic()
    last_log_time = 0.0

    while rclpy.ok():
        if not signal_node.fresh_odom_available():
            signal_node.stop_robot()
            signal_node.get_logger().error(
                'Odometry became stale during straight drive.'
            )
            return False

        dx = signal_node.odom_x - start_x
        dy = signal_node.odom_y - start_y
        moved = (dx * dx + dy * dy) ** 0.5
        remaining = travel_distance - moved

        if remaining <= 0.0:
            signal_node.stop_robot()
            signal_node.get_logger().warn(
                f'Straight approach complete: '
                f'moved={moved:.3f}m, '
                f'locked_depth={locked_depth:.3f}m.'
            )
            return True

        if time.monotonic() - straight_start >= straight_timeout:
            signal_node.stop_robot()
            signal_node.get_logger().error(
                'Straight approach timeout.'
            )
            return False

        # 마지막 10cm에서는 속도를 낮춤
        speed = STRAIGHT_SPEED_MPS
        if remaining < 0.10:
            speed = max(0.035, STRAIGHT_SPEED_MPS * 0.55)

        signal_node.publish_twist(
            linear_x=speed,
            angular_z=0.0,
        )

        now = time.monotonic()
        if now - last_log_time >= 0.5:
            last_log_time = now
            signal_node.get_logger().info(
                f'straight moved={moved:.3f}m, '
                f'remaining={remaining:.3f}m, '
                f'speed={speed:.3f}m/s'
            )

        time.sleep(0.05)

    signal_node.stop_robot()
    return False


def hold_position(signal_node):
    signal_node.get_logger().warn(
        f'Holding position for {HOLD_TIME_SEC:.1f} seconds.'
    )

    hold_start = time.monotonic()

    while (
        rclpy.ok()
        and time.monotonic() - hold_start < HOLD_TIME_SEC
    ):
        signal_node.stop_robot()
        time.sleep(0.1)

    signal_node.stop_robot()
    signal_node.get_logger().info(
        'Hold completed. Restarting patrol from waypoint 1.'
    )


def execute_patrol_cycle(navigator, signal_node):
    goals = create_patrol_goals(navigator)

    apply_patrol_speed_limit(navigator)

    navigator.info(
        f'Starting a fresh patrol cycle: '
        f'{LAP_COUNT} laps, {len(goals)} waypoints.'
    )
    navigator.followWaypoints(goals)

    last_waypoint_index = -1

    while rclpy.ok() and not navigator.isTaskComplete():
        signal_node.update_rearm_state()

        if (
            signal_node.detection_armed
            and signal_node.animal_detected
            and signal_node.fresh_target_available()
        ):
            navigator.warn(
                'Animal detected during patrol. '
                'Canceling Nav2 waypoint task.'
            )

            signal_node.detection_armed = False
            cancel_navigation_and_wait(navigator)
            signal_node.stop_robot()

            return 'detected'

        feedback = navigator.getFeedback()

        if feedback is not None:
            current_index = feedback.current_waypoint

            if current_index != last_waypoint_index:
                current_lap = (
                    current_index
                    // len(ONE_LAP_WAYPOINTS)
                ) + 1
                waypoint_in_lap = (
                    current_index
                    % len(ONE_LAP_WAYPOINTS)
                ) + 1

                navigator.info(
                    f'Lap {current_lap}/{LAP_COUNT}, '
                    f'waypoint {waypoint_in_lap}/'
                    f'{len(ONE_LAP_WAYPOINTS)}'
                )

                last_waypoint_index = current_index

        time.sleep(0.05)

    result = navigator.getResult()

    if result == TaskResult.SUCCEEDED:
        return 'completed'

    if result == TaskResult.CANCELED:
        navigator.warn(
            'Patrol was canceled without a valid detection event.'
        )
        return 'canceled'

    navigator.error(
        'Patrol failed.'
    )
    return 'failed'


def main():
    rclpy.init()

    signal_node = MissionSignalNode()
    signal_executor = SingleThreadedExecutor()
    signal_executor.add_node(signal_node)

    signal_thread = threading.Thread(
        target=signal_executor.spin,
        daemon=True,
    )
    signal_thread.start()

    navigator = TurtleBot4Navigator(
        namespace=ROBOT_NAMESPACE
    )

    try:
        navigator.info(
            'Navigator initialized. Waiting for observer start signal.'
        )

        while (
            rclpy.ok()
            and not signal_node.start_received
        ):
            time.sleep(0.1)

        if not rclpy.ok():
            return

        if not navigator.getDockedStatus():
            navigator.info(
                'Robot is not docked. Docking before initialization.'
            )
            navigator.dock()

        initial_pose = navigator.getPoseStamped(
            INITIAL_POSE_POSITION,
            INITIAL_POSE_DIRECTION,
        )

        navigator.setInitialPose(initial_pose)
        navigator.waitUntilNav2Active()

        navigator.info(
            'Start signal received. Undocking robot.'
        )
        navigator.undock()

        while rclpy.ok():
            patrol_result = execute_patrol_cycle(
                navigator,
                signal_node,
            )

            if patrol_result == 'detected':
                approach_success = run_fixed_depth_approach(
                    signal_node
                )

                if not approach_success:
                    navigator.error(
                        'Approach failed. Automatic patrol restart '
                        'is blocked for safety.'
                    )
                    return

                hold_position(signal_node)

                # This causes the full two-lap patrol to start again
                # from waypoint 1.
                continue

            if patrol_result == 'completed':
                navigator.info(
                    'Two full laps completed with no active event.'
                )
                navigator.info(
                    'Starting docking.'
                )
                navigator.dock()
                navigator.info(
                    'Docking completed.'
                )
                return

            navigator.error(
                f'Patrol ended abnormally: {patrol_result}. '
                'Automatic docking will not be attempted.'
            )
            return

    except KeyboardInterrupt:
        navigator.warn(
            'Keyboard interrupt received.'
        )

        try:
            navigator.cancelTask()
        except Exception:
            pass

        signal_node.stop_robot()

    except Exception as exc:
        navigator.error(
            f'Unexpected error: {exc}'
        )

        try:
            navigator.cancelTask()
        except Exception:
            pass

        signal_node.stop_robot()

    finally:
        signal_node.stop_robot()
        signal_executor.shutdown()
        signal_node.destroy_node()
        navigator.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
