#!/usr/bin/env python3

import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool
from ultralytics import YOLO

from amr.patrol_waypoints_config import (
    DETECTION_TOPIC,
    ROBOT_NAMESPACE,
    TARGET_TOPIC,
)


# =========================================================
# Robot / model settings
# =========================================================

RGB_TOPIC = f'{ROBOT_NAMESPACE}/oakd/rgb/preview/image_raw'
DEPTH_TOPIC = f'{ROBOT_NAMESPACE}/oakd/stereo/image_raw'
CAMERA_INFO_TOPIC = f'{ROBOT_NAMESPACE}/oakd/stereo/camera_info'

MODEL_PATH = '/home/rokey/second_2/rokey_pjt/rokey_pjt/best.pt'
TARGET_CLASS = 'animals'
CONF_THRESHOLD = 0.55

# Ultralytics ByteTrack 설정
TRACKER_CONFIG = 'bytetrack.yaml'
TRACK_UNLOCK_MISS_FRAMES = 15

SYNC_QUEUE = 20
SYNC_SLOP_SEC = 0.05

PATCH_RADIUS = 7
MIN_DEPTH_M = 0.20
MAX_DEPTH_M = 5.00
RANSAC_ITERATIONS = 80
RANSAC_THRESHOLD_M = 0.035
MIN_INLIERS = 8

CORR_A = -0.09944143
CORR_B = 1.09568900
CORR_C = -0.07843195

# Prevent a single noisy frame from triggering the mission
DETECTION_CONFIRM_FRAMES = 3

# Publish False after this many consecutive misses
DETECTION_CLEAR_FRAMES = 5


class AnimalDepthDetector(Node):
    def __init__(self):
        super().__init__('animal_depth_detector')

        self.bridge = CvBridge()
        self.model = YOLO(MODEL_PATH)
        self.rng = np.random.default_rng()

        self.confirm_count = 0
        self.miss_count = 0
        self.detected_state = False

        self.locked_track_id = None
        self.track_miss_count = 0

        self.should_exit = False
        self.last_log_time = 0.0

        self.target_pub = self.create_publisher(
            PointStamped,
            TARGET_TOPIC,
            10,
        )
        self.detected_pub = self.create_publisher(
            Bool,
            DETECTION_TOPIC,
            10,
        )

        self.rgb_sub = Subscriber(
            self,
            Image,
            RGB_TOPIC,
            qos_profile=qos_profile_sensor_data,
        )
        self.depth_sub = Subscriber(
            self,
            Image,
            DEPTH_TOPIC,
            qos_profile=qos_profile_sensor_data,
        )

        self.sync = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub],
            queue_size=SYNC_QUEUE,
            slop=SYNC_SLOP_SEC,
        )
        self.sync.registerCallback(self.synced_callback)

        cv2.namedWindow('Animal RGB', cv2.WINDOW_NORMAL)
        cv2.namedWindow('Animal Depth', cv2.WINDOW_NORMAL)

        self.get_logger().info(
            f'Detector ready: class={TARGET_CLASS}, '
            f'detection={DETECTION_TOPIC}, target={TARGET_TOPIC}'
        )

    def synced_callback(self, rgb_msg, depth_msg):
        if self.should_exit:
            return

        try:
            rgb = self.bridge.imgmsg_to_cv2(
                rgb_msg,
                desired_encoding='bgr8',
            )
            depth = self.bridge.imgmsg_to_cv2(
                depth_msg,
                desired_encoding='passthrough',
            )
        except Exception as exc:
            self.get_logger().error(f'CvBridge failed: {exc}')
            return

        detection = self.detect_best_target(rgb)
        rgb_view = rgb.copy()
        depth_view = self.depth_preview(depth)

        valid_target = False

        if detection is not None:
            du, dv = self.rgb_to_depth(
                detection['center'],
                rgb.shape,
                depth.shape,
            )
            corrected, stats = self.estimate_depth(
                depth,
                du,
                dv,
            )

            detection['depth_center'] = (du, dv)
            detection['depth_m'] = corrected
            detection['stats'] = stats

            self.draw(rgb_view, depth_view, detection)

            if corrected is not None:
                valid_target = True

                depth_width = depth.shape[1]
                depth_center_x = (depth_width - 1) / 2.0
                horizontal_error = (
                    float(du) - depth_center_x
                ) / max(depth_center_x, 1.0)

                target_msg = PointStamped()
                target_msg.header = depth_msg.header
                target_msg.point.x = float(
                    np.clip(horizontal_error, -1.0, 1.0)
                )
                target_msg.point.y = float(detection['conf'])
                target_msg.point.z = float(corrected)
                self.target_pub.publish(target_msg)

                now = time.monotonic()
                if now - self.last_log_time >= 0.5:
                    self.last_log_time = now
                    self.get_logger().info(
                        f'ID={detection["track_id"]}, '
                        f'target depth={corrected:.3f}m, '
                        f'horizontal_error={horizontal_error:+.3f}, '
                        f'confidence={detection["conf"]:.2f}'
                    )

        self.update_detection_state(valid_target)

        cv2.imshow('Animal RGB', rgb_view)
        cv2.imshow('Animal Depth', depth_view)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            self.should_exit = True

    def update_detection_state(self, valid_target):
        if valid_target:
            self.confirm_count += 1
            self.miss_count = 0

            if (
                not self.detected_state
                and self.confirm_count >= DETECTION_CONFIRM_FRAMES
            ):
                self.detected_state = True
                self.publish_detection(True)
        else:
            self.confirm_count = 0
            self.miss_count += 1

            if (
                self.detected_state
                and self.miss_count >= DETECTION_CLEAR_FRAMES
            ):
                self.detected_state = False
                self.publish_detection(False)

    def publish_detection(self, value):
        msg = Bool()
        msg.data = bool(value)
        self.detected_pub.publish(msg)

        self.get_logger().warn(
            f'{DETECTION_TOPIC}={value}'
        )

    def detect_best_target(self, frame):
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
                    'center': (
                        int(round((x1 + x2) / 2.0)),
                        int(round((y1 + y2) / 2.0)),
                    ),
                    'conf': confidence,
                })

        if not candidates:
            self.track_miss_count += 1

            if (
                self.track_miss_count
                >= TRACK_UNLOCK_MISS_FRAMES
            ):
                if self.locked_track_id is not None:
                    self.get_logger().warn(
                        f'Lost track ID {self.locked_track_id}. '
                        f'Unlocking target.'
                    )

                self.locked_track_id = None
                self.track_miss_count = 0

            return None

        if self.locked_track_id is None:
            selected = max(
                candidates,
                key=lambda item: item['conf'],
            )

            self.locked_track_id = selected['track_id']
            self.track_miss_count = 0

            self.get_logger().warn(
                f'Locked target ID: {self.locked_track_id}'
            )

            return selected

        for candidate in candidates:
            if candidate['track_id'] == self.locked_track_id:
                self.track_miss_count = 0
                return candidate

        self.track_miss_count += 1

        if (
            self.track_miss_count
            >= TRACK_UNLOCK_MISS_FRAMES
        ):
            self.get_logger().warn(
                f'Track ID {self.locked_track_id} was not found '
                f'for {TRACK_UNLOCK_MISS_FRAMES} frames. Unlocking.'
            )

            self.locked_track_id = None
            self.track_miss_count = 0

        return None

    @staticmethod
    def rgb_to_depth(point, rgb_shape, depth_shape):
        rgb_h, rgb_w = rgb_shape[:2]
        depth_h, depth_w = depth_shape[:2]
        u, v = point

        du = int(
            round(u * (depth_w - 1) / max(rgb_w - 1, 1))
        )
        dv = int(
            round(v * (depth_h - 1) / max(rgb_h - 1, 1))
        )

        return (
            int(np.clip(du, 0, depth_w - 1)),
            int(np.clip(dv, 0, depth_h - 1)),
        )

    @staticmethod
    def to_meters(depth_patch):
        values = depth_patch.astype(np.float32)

        if np.issubdtype(depth_patch.dtype, np.integer):
            values /= 1000.0
        else:
            finite = values[np.isfinite(values)]
            if (
                finite.size
                and np.median(finite) > MAX_DEPTH_M * 2.0
            ):
                values /= 1000.0

        return values

    @staticmethod
    def correct_depth(raw):
        return (
            CORR_A * raw * raw
            + CORR_B * raw
            + CORR_C
        )

    def estimate_depth(self, depth, x, y):
        height, width = depth.shape[:2]

        x1 = max(0, x - PATCH_RADIUS)
        x2 = min(width, x + PATCH_RADIUS + 1)
        y1 = max(0, y - PATCH_RADIUS)
        y2 = min(height, y + PATCH_RADIUS + 1)

        patch = self.to_meters(depth[y1:y2, x1:x2])

        values = patch[
            np.isfinite(patch)
            & (patch > MIN_DEPTH_M)
            & (patch < MAX_DEPTH_M)
        ]

        stats = {
            'valid': int(values.size),
            'inliers': 0,
            'raw': 0.0,
            'bounds': (x1, y1, x2, y2),
        }

        if values.size < MIN_INLIERS:
            return None, stats

        best_mask = None
        best_count = 0
        best_error = np.inf

        for _ in range(RANSAC_ITERATIONS):
            sample = float(
                values[self.rng.integers(0, values.size)]
            )
            residual = np.abs(values - sample)
            mask = residual < RANSAC_THRESHOLD_M
            count = int(np.count_nonzero(mask))

            if count == 0:
                continue

            error = float(np.mean(residual[mask]))

            if (
                count > best_count
                or (
                    count == best_count
                    and error < best_error
                )
            ):
                best_mask = mask
                best_count = count
                best_error = error

        if best_mask is None or best_count < MIN_INLIERS:
            stats['inliers'] = best_count
            return None, stats

        raw = float(np.median(values[best_mask]))
        stats['inliers'] = int(
            np.count_nonzero(best_mask)
        )
        stats['raw'] = raw

        return float(self.correct_depth(raw)), stats

    def depth_preview(self, depth):
        meters = self.to_meters(depth)
        preview = np.nan_to_num(
            meters,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        preview = np.clip(preview, 0.0, 3.0)
        preview = (preview / 3.0 * 255).astype(np.uint8)

        return cv2.applyColorMap(
            preview,
            cv2.COLORMAP_JET,
        )

    @staticmethod
    def draw(rgb, depth, detection):
        x1, y1, x2, y2 = detection['bbox']
        u, v = detection['center']
        du, dv = detection['depth_center']

        if detection['depth_m'] is None:
            text = 'invalid'
        else:
            text = f'{detection["depth_m"]:.2f}m'

        cv2.rectangle(
            rgb,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )
        cv2.circle(
            rgb,
            (u, v),
            5,
            (0, 255, 255),
            -1,
        )
        cv2.putText(
            rgb,
            f'{TARGET_CLASS} ID:{detection["track_id"]} '
            f'{detection["conf"]:.2f} {text}',
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )

        bx1, by1, bx2, by2 = detection['stats']['bounds']

        cv2.rectangle(
            depth,
            (bx1, by1),
            (bx2 - 1, by2 - 1),
            (255, 255, 255),
            1,
        )
        cv2.circle(
            depth,
            (du, dv),
            5,
            (255, 255, 255),
            -1,
        )
        cv2.putText(
            depth,
            text,
            (du + 8, max(20, dv - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )


def main():
    rclpy.init()
    node = AnimalDepthDetector()

    try:
        while rclpy.ok() and not node.should_exit:
            rclpy.spin_once(
                node,
                timeout_sec=0.1,
            )
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
