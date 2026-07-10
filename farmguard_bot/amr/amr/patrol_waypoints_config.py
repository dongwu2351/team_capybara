"""순찰 미션 공통 토픽, 위치, waypoint 설정."""

import math
from pathlib import Path

try:
    from ament_index_python.packages import get_package_share_directory
except ImportError:                                      # source 실행 시 ament index가 없을 때 대비
    get_package_share_directory = None

ROBOT_NAMESPACE = "/robot11"                              # TurtleBot4Navigator 생성 시 사용할 AMR namespace

START_TOPIC = "/undock_signal"                            # 외부 시작 신호 토픽
DETECTION_TOPIC = f"{ROBOT_NAMESPACE}/animal_detected"    # YOLO 유해동물 탐지 상태 토픽
TARGET_TOPIC = f"{ROBOT_NAMESPACE}/yolo/animal_target"    # YOLO target 중심 오차와 depth 토픽
RGB_TOPIC = f"{ROBOT_NAMESPACE}/oakd/rgb/image_raw/compressed"  # YOLO 입력 RGB 압축 이미지 토픽
DEPTH_TOPIC = f"{ROBOT_NAMESPACE}/oakd/stereo/image_raw"  # depth 추정용 stereo depth 토픽
CAMERA_INFO_TOPIC = f"{ROBOT_NAMESPACE}/oakd/stereo/camera_info"  # camera calibration 확인용 예비 토픽
DEBUG_IMAGE_TOPIC = f"{ROBOT_NAMESPACE}/yolo/debug_image/compressed"  # detector 시각화 이미지 토픽
CMD_VEL_TOPIC = f"{ROBOT_NAMESPACE}/cmd_vel"              # tracking 접근 제어 속도 명령 토픽
ODOM_TOPIC = f"{ROBOT_NAMESPACE}/odom"                    # legacy tracking 원본 참고용 odometry 토픽

PATROL_START_TOPIC = "/patrol_start"                      # 모듈 내부 순찰 시작 전달 토픽
PATROL_CANCEL_TOPIC = "/patrol_cancel"                    # legacy 단순 cancel 테스트용 토픽
TRACKING_START_TOPIC = "/tracking_start"                  # 탐지 후 tracking 접근 시작 요청 토픽
TRACKING_DONE_TOPIC = "/tracking_done"                    # tracking 접근/퇴치 확인 완료 토픽
TRACKING_FAILED_TOPIC = "/tracking_failed"                # tracking 접근 실패 알림 토픽
DOCK_START_TOPIC = "/dock_start"                          # 순찰 성공 후 docking 요청 토픽
DOCK_DONE_TOPIC = "/dock_done"                            # docking 완료 알림 토픽

INITIAL_POSE_POSITION = [0.01, 0.01]                      # Nav2 초기 pose 위치
INITIAL_POSE_DIRECTION = "NORTH"                          # Nav2 초기 pose 방향

LAP_COUNT = 2                                             # 프로젝트 요구사항: waypoint 2바퀴 순찰

TARGET_CLASS = "animals"                                  # YOLO class 이름
CONF_THRESHOLD = 0.70                                     # patrol detector 신뢰도 기준
YOLO_IMAGE_SIZE = 320                                     # YOLO 내부 추론 입력 크기
WEBCAM_CONF_THRESHOLD = 0.65                              # observer 시작 신호 신뢰도 기준
WEBCAM_INDEX = 2                                          # 관제탑 웹캠 번호
PUBLISH_DEBUG_IMAGE = True                                # detector debug image 토픽 발행 여부

TRACKER_CONFIG = "bytetrack.yaml"                         # Ultralytics ByteTrack 설정 파일
TRACK_UNLOCK_MISS_FRAMES = 15                             # track id 잠금 해제 miss frame 수
SYNC_QUEUE = 5                                            # RGB/depth message filter queue 크기
SYNC_SLOP_SEC = 0.05                                      # RGB/depth 동기 허용 시간

PATCH_RADIUS = 7                                          # depth 추정 patch 반경
MIN_DEPTH_M = 0.20                                        # 유효 depth 최소값
MAX_DEPTH_M = 5.00                                        # 유효 depth 최대값
RANSAC_ITERATIONS = 80                                    # depth RANSAC 반복 횟수
RANSAC_THRESHOLD_M = 0.035                                # depth RANSAC inlier 기준
MIN_INLIERS = 8                                           # depth 추정 최소 inlier 수
CORR_A = -0.09944143                                      # depth 보정 2차항
CORR_B = 1.09568900                                       # depth 보정 1차항
CORR_C = -0.07843195                                      # depth 보정 상수항
DETECTION_CONFIRM_FRAMES = 3                              # true 전환 전 연속 탐지 frame 수
DETECTION_CLEAR_FRAMES = 5                                # false 전환 전 연속 miss frame 수

STOP_DISTANCE_M = 0.65                                    # 동물 앞 접근 정지 목표 거리
TARGET_FRESH_TIMEOUT_SEC = 1.5                            # 최근 target 메시지를 유효하게 보는 시간
TRACK_KP = 0.25                                           # tracking 좌우 정렬 비례 제어 계수
TRACK_MAX_ANGULAR_SPEED = 0.12                            # tracking 최대 회전 속도
TRACK_MIN_ANGULAR_SPEED = 0.04                            # tracking 최소 회전 속도
TRACK_LINEAR_SPEED = 0.07                                 # tracking 전진 속도
TRACK_SLOWDOWN_MARGIN_M = 0.10                            # 목표 거리 근처 감속 구간
SEARCH_ANGULAR_SPEED = 0.15                               # target 소실 시 재탐색 회전 속도
SEARCH_FULL_TURN_SEC = (2.0 * math.pi) / SEARCH_ANGULAR_SPEED  # 한 바퀴 재탐색 시간
STATIONARY_ERROR_EPS = 0.03                               # 정지 판정 좌우 오차 변화량
STATIONARY_DISTANCE_EPS = 0.05                            # 정지 판정 거리 변화량
STATIONARY_TIMEOUT_SEC = 5.0                              # target 정지 유지 시 퇴치 완료 시간
REARM_CLEAR_SEC = 2.0                                     # 같은 target 재탐지 방지 후 재무장 시간
PATROL_SPEED_LIMIT_PERCENT = 35.0                         # 순찰 중 Nav2 속도 제한 비율


def package_model_path():                                 # 설치/share 또는 source 기준 best.pt 경로 반환
    if get_package_share_directory is not None:
        try:
            return str(
                Path(get_package_share_directory("amr"))
                / "models"
                / "best.pt"
            )
        except Exception:
            pass

    return str(Path(__file__).resolve().parents[1] / "models" / "best.pt")


MODEL_PATH = package_model_path()                         # YOLO 모델 파일 경로

ONE_LAP_WAYPOINTS = [                                     # 한 바퀴를 구성하는 waypoint 목록
    (
        [-0.0117089684844017, -1.4223928356170654],
        "EAST",
    ),
    (
        [-0.4308968484401703, -1.6823928356170654],
        "SOUTH",
    ),
    (
        [-1.4817089684844017, -1.2423928356170654],
        "WEST",
    ),
    (
        [-1.009095549583435, -0.40335115790367126],
        "SOUTH",
    ),
    (
        [-0.18457950592041016, -0.0022827732563019],
        "NORTH",
    ),
]
