#!/usr/bin/env python3
"""
관제탑 웹캠 -> YOLO+ByteTrack 추적 -> 호모그래피 변환 -> map 좌표 발행

전제조건:
    - calibrate_homography.py 로 ground_homography.npy 가 먼저 만들어져 있어야 함
    - best.pt (YOLO 가중치)가 같은 디렉토리 또는 MODEL_PATH 경로에 있어야 함

발행 토픽:
    /world/animal_pose   (geometry_msgs/PoseStamped, frame_id='map')
        -> herding_coordinator 가 구독
    /undock_signal        (std_msgs/Bool)
        -> 최초 확정 탐지 시 True를 짧은 간격으로 몇 번 반복 발행
           (구독자가 최초 발행분을 놓치는 경우 대비, 기존 observer.py와 동일한 트리거)
    /status_event         (std_msgs/String)
        -> 기존 관제탑 로직과 동일한 이벤트 로그
"""

import json
from datetime import datetime

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from std_msgs.msg import Bool, String
from ultralytics import YOLO


# =========================================================
# 설정
# =========================================================

CAMERA_INDEX = 2
MODEL_PATH = 'best.pt'
HOMOGRAPHY_PATH = 'ground_homography.npy'

TARGET_CLASS = 'animal'
CONF_THRESHOLD = 0.60
TRACKER_CONFIG = 'bytetrack.yaml'

# 락온한 트랙을 이 프레임 수만큼 연속으로 놓치면 잠금 해제
TRACK_UNLOCK_MISS_FRAMES = 15

# 탐지 확정/해제에 필요한 연속 프레임 수 (한 프레임 노이즈로 오작동 방지)
DETECTION_CONFIRM_FRAMES = 3
DETECTION_CLEAR_FRAMES = 5

WORLD_POSE_TOPIC = '/world/animal_pose'
START_TOPIC = '/undock_signal'
STATUS_EVENT_TOPIC = '/status_event'
ROBOT_ID = 'TOWER'

PUBLISH_RATE_HZ = 10.0

# /undock_signal 구독자가 discovery 타이밍상 최초 발행분을 놓치는 경우를 대비해,
# 감지 확정 시 1회만 보내지 않고 일정 횟수/간격으로 반복 발행한다.
START_SIGNAL_REPEAT_COUNT = 10
START_SIGNAL_REPEAT_INTERVAL_SEC = 0.5

# /undock_signal은 감지 확정 시 짧은 간격으로 몇 번 반복 발행되는 신호라,
# 늦게 뜬 구독자(coordinator)도 마지막 값을 받을 수 있도록
# TRANSIENT_LOCAL(latched)로 설정한다.
# 구독자 쪽도 반드시 같은 durability로 맞춰야 정상 수신된다.
LATCHED_QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
)


def now_str():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


class TowerWorldDetector(Node):
    def __init__(self):
        super().__init__('tower_world_detector')

        self.model = YOLO(MODEL_PATH)

        try:
            self.H = np.load(HOMOGRAPHY_PATH)
            self.get_logger().info(f'호모그래피 로드 완료: {HOMOGRAPHY_PATH}')
        except FileNotFoundError:
            self.get_logger().error(
                f'{HOMOGRAPHY_PATH} 를 찾을 수 없습니다. '
                f'calibrate_homography.py 를 먼저 실행하세요.'
            )
            raise

        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            self.get_logger().error(f'카메라 {CAMERA_INDEX}번을 열 수 없습니다.')
            raise RuntimeError('camera open failed')

        self.locked_track_id = None
        self.track_miss_count = 0

        self.confirm_count = 0
        self.miss_count = 0
        self.detected_state = False
        self.start_sent = False
        self.start_repeat_remaining = 0
        self.start_repeat_timer = None

        self.world_pose_pub = self.create_publisher(
            PoseStamped, WORLD_POSE_TOPIC, 10,
        )
        self.start_pub = self.create_publisher(Bool, START_TOPIC, LATCHED_QOS)
        self.status_event_pub = self.create_publisher(
            String, STATUS_EVENT_TOPIC, 10,
        )

        self.timer = self.create_timer(
            1.0 / PUBLISH_RATE_HZ, self.process_frame,
        )

        self.get_logger().info('관제탑 world detector 가동 완료')
        self.get_logger().info(f'world pose 발행 토픽: {WORLD_POSE_TOPIC}')

    def _publish_start_signal(self):
        """/undock_signal을 발행하고, 남은 반복 횟수를 소진하면 타이머를 멈춘다."""
        start_msg = Bool()
        start_msg.data = True
        self.start_pub.publish(start_msg)
        self.start_repeat_remaining -= 1
        self.get_logger().info(
            f'/undock_signal 발행 (남은 반복: {self.start_repeat_remaining})'
        )

        if self.start_repeat_remaining <= 0 and self.start_repeat_timer is not None:
            self.start_repeat_timer.cancel()
            self.start_repeat_timer = None

    def publish_status_event(self, event, state):
        msg = String()
        msg.data = json.dumps({
            'robot_id': ROBOT_ID,
            'event': event,
            'state': state,
            'timestamp': now_str(),
        }, ensure_ascii=False)
        self.status_event_pub.publish(msg)
        self.get_logger().warn(f'{STATUS_EVENT_TOPIC}: {msg.data}')

    def pixel_to_world(self, u, v):
        """호모그래피로 픽셀 좌표를 map 평면 좌표로 변환."""
        pt = np.array([u, v, 1.0])
        world = self.H @ pt
        world /= world[2]
        return float(world[0]), float(world[1])

    def detect_and_track(self, frame):
        """YOLO+ByteTrack으로 추론하고, TARGET_CLASS 후보 중 하나를
        트랙 ID로 잠가(lock) 추적하며 그 후보를 반환."""
        result = self.model.track(
            frame,
            conf=CONF_THRESHOLD,
            persist=True,
            tracker=TRACKER_CONFIG,
            verbose=False,
        )[0]

        candidates = []

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                name = str(result.names[class_id])

                if name.lower() != TARGET_CLASS.lower():
                    continue
                if box.id is None:
                    continue

                track_id = int(box.id[0].item())
                confidence = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                candidates.append({
                    'track_id': track_id,
                    'bbox': tuple(map(int, (x1, y1, x2, y2))),
                    'conf': confidence,
                })

        if not candidates:
            self.track_miss_count += 1
            if self.track_miss_count >= TRACK_UNLOCK_MISS_FRAMES:
                if self.locked_track_id is not None:
                    self.get_logger().warn(
                        f'트랙 ID {self.locked_track_id} 놓침. 잠금 해제.'
                    )
                self.locked_track_id = None
                self.track_miss_count = 0
            return None

        if self.locked_track_id is None:
            selected = max(candidates, key=lambda item: item['conf'])
            self.locked_track_id = selected['track_id']
            self.track_miss_count = 0
            self.get_logger().warn(f'타겟 락온: ID {self.locked_track_id}')
            return selected

        for candidate in candidates:
            if candidate['track_id'] == self.locked_track_id:
                self.track_miss_count = 0
                return candidate

        self.track_miss_count += 1
        if self.track_miss_count >= TRACK_UNLOCK_MISS_FRAMES:
            self.get_logger().warn(
                f'트랙 ID {self.locked_track_id} 를 '
                f'{TRACK_UNLOCK_MISS_FRAMES}프레임 연속 못 찾음. 잠금 해제.'
            )
            self.locked_track_id = None
            self.track_miss_count = 0

        return None

    def update_detection_state(self, valid):
        """연속 프레임 카운트로 확정 탐지 여부를 판정 (노이즈 방지)."""
        if valid:
            self.confirm_count += 1
            self.miss_count = 0

            if not self.detected_state and self.confirm_count >= DETECTION_CONFIRM_FRAMES:
                self.detected_state = True
                self.publish_status_event('TOWER_DETECTED', '감지')

                if not self.start_sent:
                    self.start_sent = True
                    self.start_repeat_remaining = START_SIGNAL_REPEAT_COUNT
                    self.get_logger().warn(
                        f'최초 확정 탐지. undock 신호 발행 시작 '
                        f'({START_SIGNAL_REPEAT_COUNT}회, '
                        f'{START_SIGNAL_REPEAT_INTERVAL_SEC}s 간격 반복).'
                    )
                    self._publish_start_signal()
                    self.start_repeat_timer = self.create_timer(
                        START_SIGNAL_REPEAT_INTERVAL_SEC,
                        self._publish_start_signal,
                    )
        else:
            self.confirm_count = 0
            self.miss_count += 1

            if self.detected_state and self.miss_count >= DETECTION_CLEAR_FRAMES:
                self.detected_state = False
                self.publish_status_event('TOWER_LOST', '소실')

    def process_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().error('웹캠 프레임을 읽을 수 없습니다.')
            return

        detection = self.detect_and_track(frame)
        valid = detection is not None

        if valid:
            x1, y1, x2, y2 = detection['bbox']

            # bbox 하단 중앙 = 발이 지면에 닿는 지점.
            # 중심점(center)을 쓰면 몸통 높이 때문에 호모그래피 가정이 깨져
            # 오차가 커지므로 반드시 하단을 써야 함.
            foot_u = int((x1 + x2) / 2)
            foot_v = int(y2)

            world_x, world_y = self.pixel_to_world(foot_u, foot_v)

            pose_msg = PoseStamped()
            pose_msg.header.frame_id = 'map'
            pose_msg.header.stamp = self.get_clock().now().to_msg()
            pose_msg.pose.position.x = world_x
            pose_msg.pose.position.y = world_y
            pose_msg.pose.position.z = 0.0
            pose_msg.pose.orientation.w = 1.0

            self.world_pose_pub.publish(pose_msg)

            # 디버그 시각화
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.circle(frame, (foot_u, foot_v), 5, (0, 255, 255), -1)

            label_bbox = (
                f'ID:{detection["track_id"]} '
                f'bbox=({x1},{y1})-({x2},{y2})'
            )
            label_world = (
                f'foot=({foot_u},{foot_v})px  '
                f'map=({world_x:.2f},{world_y:.2f})m'
            )

            cv2.putText(
                frame, label_bbox,
                (x1, max(20, y1 - 30)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2,
            )
            cv2.putText(
                frame, label_world,
                (x1, max(40, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2,
            )

        self.update_detection_state(valid)

        cv2.imshow('tower world detector', frame)
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = TowerWorldDetector()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cap.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
