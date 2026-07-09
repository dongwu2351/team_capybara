"""순찰 미션 공통 토픽, 위치, waypoint 설정."""

ROBOT_NAMESPACE = "/robot11"                              # TurtleBot4Navigator 생성 시 사용할 AMR namespace

START_TOPIC = "/undock_signal"                            # 외부 시작 신호 토픽
DETECTION_TOPIC = f"{ROBOT_NAMESPACE}/animal_detected"    # YOLO 유해동물 탐지 상태 토픽
TARGET_TOPIC = f"{ROBOT_NAMESPACE}/yolo/animal_target"    # YOLO target 중심 오차와 depth 토픽
CMD_VEL_TOPIC = f"{ROBOT_NAMESPACE}/cmd_vel"              # tracking 접근 제어 속도 명령 토픽
ODOM_TOPIC = f"{ROBOT_NAMESPACE}/odom"                    # tracking 직진 거리 계산용 odometry 토픽

PATROL_START_TOPIC = "/patrol_start"                      # 모듈 내부 순찰 시작 전달 토픽
PATROL_CANCEL_TOPIC = "/patrol_cancel"                    # 모듈 내부 순찰 취소 전달 토픽
TRACKING_START_TOPIC = "/tracking_start"                  # 탐지 후 tracking 접근 시작 요청 토픽
TRACKING_DONE_TOPIC = "/tracking_done"                    # tracking 접근/퇴치 확인 완료 토픽
TRACKING_FAILED_TOPIC = "/tracking_failed"                # tracking 접근 실패 알림 토픽
DOCK_START_TOPIC = "/dock_start"                          # 순찰 성공 후 docking 요청 토픽
DOCK_DONE_TOPIC = "/dock_done"                            # docking 완료 알림 토픽

INITIAL_POSE_POSITION = [0.01, 0.01]                      # Nav2 초기 pose 위치
INITIAL_POSE_DIRECTION = "NORTH"                          # Nav2 초기 pose 방향

LAP_COUNT = 2                                             # 프로젝트 요구사항: waypoint 2바퀴 순찰

STOP_DISTANCE_M = 0.9                                     # 동물 앞 접근 정지 목표 거리
PRE_LEFT_ANGULAR_SPEED = 0.08                             # Nav2 취소 직후 시야 보정용 좌회전 속도
PRE_LEFT_DURATION_SEC = 0.45                              # Nav2 취소 직후 시야 보정용 좌회전 시간
ALIGN_KP = 0.25                                           # target 중심 정렬 비례 제어 계수
ALIGN_MAX_ANGULAR_SPEED = 0.12                            # 중심 정렬 최대 회전 속도
ALIGN_MIN_ANGULAR_SPEED = 0.04                            # 중심 정렬 최소 회전 속도
ALIGN_CENTER_TOLERANCE = 0.14                             # 중심 정렬 허용 오차
ALIGN_STABLE_FRAMES = 3                                   # 중심 정렬 완료 판정 연속 frame 수
ALIGN_TIMEOUT_SEC = 12.0                                  # 중심 정렬 최대 대기 시간
DEPTH_LOCK_MIN_M = 0.20                                   # 첫 depth 고정 최소 거리
DEPTH_LOCK_MAX_M = 4.00                                   # 첫 depth 고정 최대 거리
STRAIGHT_SPEED_MPS = 0.07                                 # depth 고정 후 직진 접근 속도
STRAIGHT_TIMEOUT_MARGIN_SEC = 8.0                         # 직진 접근 timeout 여유 시간
ODOM_TIMEOUT_SEC = 1.0                                    # odom stale 판정 시간
TARGET_CLEAR_CONFIRM_SEC = 10.0                           # 화면에서 사라진 상태 유지 시 퇴치 완료 판정 시간
REARM_CLEAR_SEC = 2.0                                     # 같은 target 재탐지 방지 후 재무장 시간
PATROL_SPEED_LIMIT_PERCENT = 35.0                         # 순찰 중 Nav2 속도 제한 비율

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
