# FarmGuard AMR Package

TurtleBot4 기반 FarmGuard 순찰 시스템 패키지입니다. AMR이 undocking 후 waypoint를 2바퀴 순찰하고, YOLO로 유해동물을 탐지하면 tracking 접근/퇴치 판단 후 다시 순찰을 시작합니다. 탐지 없이 순찰이 끝나면 docking합니다.

## 빠른 실행

아래 예시는 `git clone` 후 생성된 `team_capybara` 폴더의 부모 디렉터리에서 시작하는 기준입니다. 이미 `team_capybara` workspace 루트에 있다면 `cd team_capybara`는 생략합니다.

```bash
cd team_capybara
source /opt/ros/humble/setup.bash
source /etc/turtlebot4_discovery/setup.bash
export TURTLEBOT4_WS=${TURTLEBOT4_WS:-$HOME/turtlebot4_ws}
source "$TURTLEBOT4_WS/install/setup.bash"
colcon build --packages-select amr
source install/setup.bash
```

통합 실행:

```bash
ros2 run amr farmguard_patrol_system
```

미션 시작 신호:

```bash
ros2 topic pub --once /undock_signal std_msgs/msg/Bool "{data: true}"
```

플로우만 확인:

```bash
ros2 run amr farmguard_patrol_system --show-flow
```

## 기본 실행 플로우

| 순서 | 모듈 | 역할 |
| --- | --- | --- |
| 1 | `animal_depth_detector` | OAK-D RGB/Depth + YOLO ByteTrack으로 유해동물 탐지 |
| 2 | `patrol_tracking` | 탐지 후 target을 따라가고, 정지/소실 조건으로 퇴치 완료 판단 |
| 3 | `amr_dock` | `/dock_start=true` 수신 후 docking |
| 4 | `patrol_node` | waypoint 2바퀴 순찰, 탐지 시 tracking 요청, 완료 시 docking 요청 |
| 5 | `amr_undock` | `/undock_signal=true` 수신 후 Nav2 초기화, undocking, `/patrol_start=true` 발행 |

`farmguard_patrol_system.py`는 위 5개 모듈을 순서대로 실행하고 감시하는 통합 실행 파일입니다.

## 핵심 Topic

| Topic | Type | Publisher | Subscriber | 의미 |
| --- | --- | --- | --- | --- |
| `/undock_signal` | `std_msgs/msg/Bool` | 사용자 수동 publish | `amr_undock` | 전체 미션 시작 |
| `/patrol_start` | `std_msgs/msg/Bool` | `amr_undock` | `patrol_node` | undocking 후 순찰 시작 |
| `/robot11/animal_detected` | `std_msgs/msg/Bool` | `animal_depth_detector` | `patrol_node`, `patrol_tracking` | 유해동물 탐지 여부 |
| `/robot11/yolo/animal_target` | `geometry_msgs/msg/PointStamped` | `animal_depth_detector` | `patrol_node`, `patrol_tracking` | target 중심 오차, confidence, 거리 |
| `/tracking_start` | `std_msgs/msg/Bool` | `patrol_node` | `patrol_tracking` | tracking 접근 시작 |
| `/tracking_done` | `std_msgs/msg/Bool` | `patrol_tracking` | `patrol_node` | 퇴치 완료, 순찰 재시작 |
| `/tracking_failed` | `std_msgs/msg/Bool` | `patrol_tracking` | `patrol_node` | tracking 실패 |
| `/dock_start` | `std_msgs/msg/Bool` | `patrol_node` | `amr_dock` | docking 요청 |
| `/dock_done` | `std_msgs/msg/Bool` | `amr_dock` | `patrol_node` | docking 완료 |
| `/robot11/cmd_vel` | `geometry_msgs/msg/Twist` | Nav2, `patrol_tracking` | AMR base | 이동 속도 명령 |

## 파일 역할

### 기본 플로우에서 사용

| 파일 | 실행 이름 | 설명 |
| --- | --- | --- |
| `amr/farmguard_patrol_system.py` | `farmguard_patrol_system` | 모듈화된 AMR 순찰 시스템 통합 실행 파일 |
| `amr/amr_undock.py` | `amr_undock` | 시작 신호 대기, Nav2 초기 pose 설정, undocking, 순찰 시작 발행 |
| `amr/patrol_node.py` | `patrol_node` | waypoint 순찰 상태머신. 탐지 시 Nav2 취소 후 tracking 요청 |
| `amr/patrol_tracking.py` | `patrol_tracking` | target 지속 추적, 접근, 재탐색, 퇴치 완료 판정 |
| `amr/amr_dock.py` | `amr_dock` | 순찰 완료 후 docking 수행 |
| `amr/animal_depth_detector_bytetrack.py` | `animal_depth_detector` | YOLO ByteTrack + depth 기반 유해동물 탐지 |
| `amr/patrol_waypoints_config.py` | 직접 실행 없음 | namespace, topic, waypoint, YOLO/tracking 파라미터 설정 |

### 참고용 또는 legacy

| 파일 | 실행 이름 | 설명 |
| --- | --- | --- |
| `amr/follow_wait_true.py` | `follow_wait_true` | 모듈화 전 전체 로직을 한 파일에 넣은 테스트/참고용 |
| `amr/patrol_detection.py` | `patrol_detection` | 이전 단순 탐지/cancel 테스트용 |
| `amr/patrol_tracking_style_slow.py` | 직접 실행 권장 안 함 | 현재 `patrol_tracking.py`에 반영한 tracking 개발 원본 참고 파일 |
| `amr/webcam_observer.py` | `webcam_observer` | 로컬 웹캠으로 `/undock_signal`을 보내는 별도 실행용 파일. 현재 통합 실행에는 포함하지 않음 |
| `amr/observer.py` | 직접 실행 권장 안 함 | 이전 관제탑 observer 참고 파일 |

### 패키지/문서/모델

| 파일/폴더 | 설명 |
| --- | --- |
| `models/best.pt` | `animal_depth_detector`와 `webcam_observer`가 사용하는 YOLO 모델 |
| `setup.py` | ROS2 console script 등록, 모델 파일 install/share 포함 설정 |
| `package.xml` | ROS2 패키지 의존성 선언 |
| `Flow_documents/patrol_run_commands.md` | 터미널별 실행 명령어 |
| `Flow_documents/patrol_architecture.md` | 노드, topic, pub/sub 아키텍처 표 |
| `Flow_documents/patrol_run_commands.pdf` | 발표/확인용 실행 명령어 PDF |
| `Flow_documents/patrol_architecture.pdf` | 발표/확인용 아키텍처 PDF |
| `Flow_documents/patrol_three_file_flow.*` | 현재 5모듈 플로우 도식 자료. 파일명은 이전 문서 호환용으로 유지 |
| `test/` | ament Python 기본 테스트 파일 |
| `resource/amr` | ament package resource marker |

## 자주 바꾸는 설정

설정 파일:

```text
amr/patrol_waypoints_config.py
```

| 설정 | 의미 |
| --- | --- |
| `ROBOT_NAMESPACE` | 현재 AMR namespace. 기본값 `/robot11` |
| `ONE_LAP_WAYPOINTS` | 한 바퀴 waypoint 목록 |
| `LAP_COUNT` | 순찰 반복 횟수. 기본값 `2` |
| `CONF_THRESHOLD` | AMR OAK-D YOLO detector 신뢰도 기준 |
| `STOP_DISTANCE_M` | target 앞 정지 거리 |
| `TRACK_MAX_ANGULAR_SPEED` | target tracking 중 최대 회전 각속도 |
| `SEARCH_ANGULAR_SPEED` | target 소실 시 재탐색 회전 속도 |
| `PATROL_SPEED_LIMIT_PERCENT` | Nav2 waypoint 순찰 속도 제한 |

수정 후:

```bash
cd team_capybara
source /opt/ros/humble/setup.bash
colcon build --packages-select amr
source install/setup.bash
```

## 디버깅 명령어

노드 확인:

```bash
ros2 node list | grep robot11
```

topic 확인:

```bash
ros2 topic list | grep robot11
```

탐지 상태:

```bash
ros2 topic echo /robot11/animal_detected
ros2 topic echo /robot11/yolo/animal_target
```

카메라/depth 입력:

```bash
ros2 topic hz /robot11/oakd/rgb/image_raw/compressed
ros2 topic hz /robot11/oakd/stereo/image_raw
```

TF 확인:

```bash
ros2 run tf2_ros tf2_echo map odom --ros-args -r /tf:=/robot11/tf -r /tf_static:=/robot11/tf_static
ros2 run tf2_ros tf2_echo odom base_link --ros-args -r /tf:=/robot11/tf -r /tf_static:=/robot11/tf_static
```

프로세스 정리:

```bash
pkill -f "rviz2"
pkill -f "turtlebot4_navigation"
pkill -f "nav2_"
pkill -f "amcl"
pkill -f "map_server"
pkill -f "lifecycle_manager"
pkill -f "farmguard_patrol_system"
pkill -f "animal_depth_detector"
pkill -f "patrol_tracking"
pkill -f "patrol_node"
pkill -f "amr_"
ros2 daemon stop
ros2 daemon start
```

## 실행 전 주의

- `/robot11` Nav2/localization은 한 PC에서만 실행합니다.
- PC1이 Nav2를 담당하면 이 PC에서는 `farmguard_patrol_system`과 RViz만 실행합니다.
- `map -> odom` TF가 나오기 전에는 Nav2와 AMR 미션을 시작하지 않습니다.
- detection 로그에서 `synced`는 증가하는데 `raw_detections=0`이면 네트워크가 아니라 YOLO 인식/threshold/화면 문제입니다.
