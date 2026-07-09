#!/usr/bin/env python3

import threading
import time

import rclpy
from nav2_simple_commander.robot_navigator import TaskResult
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool

from turtlebot4_navigation.turtlebot4_navigator import (
    TurtleBot4Directions,
    TurtleBot4Navigator,
)


# =========================================================
# 설정
# =========================================================

ROBOT_NAMESPACE = '/robot11'
START_TOPIC = '/undock_signal'
DETECTION_TOPIC = '/animal_detected'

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
# 시작 신호 + 동물 탐지 신호 수신 노드
# =========================================================

class MissionSignalListener(Node):

    def __init__(self):
        super().__init__('mission_signal_listener')

        self.start_received = False
        self.animal_detected = False

        self.start_subscription = self.create_subscription(
            Bool,
            START_TOPIC,
            self.start_callback,
            10,
        )

        self.detection_subscription = self.create_subscription(
            Bool,
            DETECTION_TOPIC,
            self.detection_callback,
            10,
        )

        self.get_logger().info(
            f'Waiting for start signal: {START_TOPIC}'
        )
        self.get_logger().info(
            f'Waiting for detection signal: {DETECTION_TOPIC}'
        )

    def start_callback(self, msg: Bool):
        if msg.data and not self.start_received:
            self.start_received = True
            self.get_logger().info(
                'undock_signal=true received. Starting follow mission.'
            )

    def detection_callback(self, msg: Bool):
        if msg.data and not self.animal_detected:
            self.animal_detected = True
            self.get_logger().warn(
                'animal_detected=true received. Patrol will be canceled.'
            )


# =========================================================
# 메인
# =========================================================

def main():
    rclpy.init()

    signal_listener = MissionSignalListener()

    signal_executor = SingleThreadedExecutor()
    signal_executor.add_node(signal_listener)

    signal_thread = threading.Thread(
        target=signal_executor.spin,
        daemon=True,
    )
    signal_thread.start()

    # Navigator를 미리 생성해서 Nav2 연결을 준비함
    navigator = TurtleBot4Navigator(
        namespace=ROBOT_NAMESPACE
    )

    try:
        navigator.info(
            'Navigator initialized. Waiting for start signal.'
        )

        # -------------------------------------------------
        # 1. send_true.py에서 True가 올 때까지 대기
        # -------------------------------------------------
        while rclpy.ok() and not signal_listener.start_received:
            time.sleep(0.1)

        if not rclpy.ok():
            return

        navigator.info(
            'Start signal received. Beginning mission.'
        )


        # -------------------------------------------------
        # 2. 시작 전 Dock 상태 확인
        # -------------------------------------------------
        if not navigator.getDockedStatus():
            navigator.info(
                'Robot is not docked. Docking before initialization.'
            )
            navigator.dock()

        # -------------------------------------------------
        # 3. 초기 위치 설정
        # -------------------------------------------------
        initial_pose = navigator.getPoseStamped(
            INITIAL_POSE_POSITION,
            INITIAL_POSE_DIRECTION,
        )

        navigator.setInitialPose(initial_pose)
        navigator.waitUntilNav2Active()

        # -------------------------------------------------
        # 4. Undock
        # -------------------------------------------------
        navigator.info('Start signal received. Undocking robot.')
        navigator.undock()

        # -------------------------------------------------
        # 5. waypoint 생성 및 순찰 시작
        # -------------------------------------------------
        goal_pose_msgs = []

        for _ in range(LAP_COUNT):
            for position, direction in ONE_LAP_WAYPOINTS:
                pose = navigator.getPoseStamped(
                    position,
                    direction,
                )
                goal_pose_msgs.append(pose)

        total_waypoints = len(goal_pose_msgs)

        navigator.info(
            f'Starting patrol: {LAP_COUNT} laps, '
            f'{total_waypoints} total waypoints.'
        )

        navigator.followWaypoints(goal_pose_msgs)

        last_waypoint_index = -1
        patrol_canceled_by_detection = False

        # -------------------------------------------------
        # 6. 주행 중 animal_detected=true 감시
        # -------------------------------------------------
        while rclpy.ok() and not navigator.isTaskComplete():

            if signal_listener.animal_detected:
                navigator.warn(
                    'Animal detected. Canceling waypoint patrol.'
                )

                navigator.cancelTask()
                patrol_canceled_by_detection = True

                while rclpy.ok() and not navigator.isTaskComplete():
                    time.sleep(0.1)

                break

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
                        f'Lap {current_lap}/{LAP_COUNT}, '
                        f'waypoint {waypoint_in_lap}/'
                        f'{len(ONE_LAP_WAYPOINTS)}'
                    )

                    last_waypoint_index = current_index

            time.sleep(0.05)

        # -------------------------------------------------
        # 7. 탐지로 중단되면 Dock하지 않음
        # -------------------------------------------------
        if patrol_canceled_by_detection:
            navigator.info(
                'Patrol stopped because animal_detected=true was received.'
            )
            navigator.info(
                'Robot remains undocked for the next behavior.'
            )
            return

        # -------------------------------------------------
        # 8. 순찰 완료 결과 확인
        # -------------------------------------------------
        result = navigator.getResult()

        if result == TaskResult.SUCCEEDED:
            navigator.info(
                'Two patrol laps completed without detection.'
            )
            navigator.info('Starting docking.')
            navigator.dock()
            navigator.info('Docking completed.')

        elif result == TaskResult.CANCELED:
            navigator.warn(
                'Patrol was canceled unexpectedly. '
                'Automatic docking will not be attempted.'
            )

        elif result == TaskResult.FAILED:
            navigator.error(
                'Patrol failed. '
                'Automatic docking will not be attempted.'
            )

        else:
            navigator.error(
                'Invalid navigation result. '
                'Automatic docking will not be attempted.'
            )

    except KeyboardInterrupt:
        if navigator is not None:
            navigator.warn('Keyboard interrupt received.')
            try:
                navigator.cancelTask()
            except Exception:
                pass

    except Exception as exc:
        if navigator is not None:
            navigator.error(f'Unexpected error: {exc}')
            try:
                navigator.cancelTask()
            except Exception:
                pass
        else:
            signal_listener.get_logger().error(
                f'Unexpected error before navigator startup: {exc}'
            )

    finally:
        signal_executor.shutdown()
        signal_listener.destroy_node()

        if navigator is not None:
            navigator.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
