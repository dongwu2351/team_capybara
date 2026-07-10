# FarmGuard AMR 아키텍처와 Pub/Sub 확인

## 아키텍처 표

### 노드 구성

| 실행 파일 | ROS 노드 이름 | 역할 | 직접 제어 |
| --- | --- | --- | --- |
| `farmguard_patrol_system.py` | ROS 노드 아님 | `animal_depth_detector`, `patrol_tracking`, `amr_dock`, `patrol_node`, `amr_undock`를 순서대로 실행하는 통합 실행 파일 | subprocess 실행/종료 관리 |
| `follow_wait_true.py` | `mission_signal_listener` | 모듈화 전 통합 테스트 파일. 시작 신호, 탐지 신호, undocking, waypoint 순찰, docking을 한 파일에서 처리 | `TurtleBot4Navigator.dock()`, `setInitialPose()`, `waitUntilNav2Active()`, `undock()`, `followWaypoints()`, `cancelTask()` |
| `webcam_observer.py` | `webcam_observer_node` | 별도 실행용 관제탑 웹캠 노드. 현재 통합 실행 기본 대상 아님 | YOLO 추론, `/undock_signal` publish |
| `animal_depth_detector_bytetrack.py` | `animal_depth_detector` | OAK-D RGB/Depth와 YOLO ByteTrack으로 유해동물 탐지, target 중심 오차와 depth 발행 | YOLO 추론, Depth 추정, ROS topic publish |
| `amr_undock.py` | `amr_undock` | 시작 신호 수신, dock 상태 확인, Nav2 초기 pose 설정, undocking 수행, 순찰 시작 신호 발행 | `TurtleBot4Navigator.dock()`, `setInitialPose()`, `waitUntilNav2Active()`, `undock()` |
| `patrol_node.py` | `patrol_signal_node` | waypoint 2바퀴 순찰 상태머신. 탐지 시 순찰 취소 후 tracking 요청, tracking 완료 시 waypoint 1번부터 재순찰, 미탐지 완료 시 docking 요청 | `TurtleBot4Navigator.followWaypoints()`, `cancelTask()` |
| `patrol_tracking.py` | `patrol_tracking` | target 지속 추적, 정지 거리 접근, target 소실 시 한 바퀴 재탐색, 정지/소실 조건으로 퇴치 완료 판정 | `/robot11/cmd_vel` 직접 발행 |
| `amr_dock.py` | `amr_dock` | 순찰 성공 후 docking 요청 수신, docking 수행, docking 완료 신호 발행 | `TurtleBot4Navigator.dock()` |
| `patrol_detection.py` | `patrol_detection` | 이전 단순 cancel 방식 테스트용 노드. 현재 tracking 반복 플로우의 기본 실행 대상 아님 | ROS topic pub/sub |
| `patrol_waypoints_config.py` | ROS 노드 아님 | namespace, topic 이름, 초기 pose, waypoint, tracking 상수 설정 | 설정값 제공 |

### Navigator namespace 상태

현재 `follow_wait_true.py`, `amr_undock.py`, `patrol_node.py`, `amr_dock.py`는 모두 아래 방식으로 navigator를 생성합니다.

```python
TurtleBot4Navigator(namespace=ROBOT_NAMESPACE)
```

따라서 설치된 `turtlebot4_navigation`의 `TurtleBot4Navigator.__init__()`가 `namespace` 인자를 지원하지 않으면 아래 오류가 발생합니다.

```text
TypeError: TurtleBot4Navigator.__init__() got an unexpected keyword argument 'namespace'
```

### Topic Pub/Sub 구성

| Topic | Message Type | Publisher | Subscriber | 값/내용 | 의미 |
| --- | --- | --- | --- | --- | --- |
| `/undock_signal` | `std_msgs/msg/Bool` | `ros2 topic pub` 수동 시작 명령어 또는 별도 실행한 `webcam_observer.py` | `amr_undock.py` (`amr_undock`) | `data: true` | AMR 미션 시작 요청 |
| `/patrol_start` | `std_msgs/msg/Bool` | `amr_undock.py` (`amr_undock`) | `patrol_node.py` (`patrol_signal_node`) | `data: true` | undocking 완료 후 waypoint 순찰 시작 허가 |
| `/robot11/oakd/rgb/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | TurtleBot4 OAK-D | `animal_depth_detector_bytetrack.py` | JPEG frame | YOLO 입력 RGB 이미지 |
| `/robot11/oakd/stereo/image_raw` | `sensor_msgs/msg/Image` | TurtleBot4 OAK-D | `animal_depth_detector_bytetrack.py` | depth image | target 거리 추정용 depth |
| `/robot11/animal_detected` | `std_msgs/msg/Bool` | `animal_depth_detector_bytetrack.py` (`animal_depth_detector`) | `patrol_node.py`, `patrol_tracking.py` | `data: true/false` | YOLO 유해동물 탐지 상태 |
| `/robot11/yolo/animal_target` | `geometry_msgs/msg/PointStamped` | `animal_depth_detector_bytetrack.py` (`animal_depth_detector`) | `patrol_node.py`, `patrol_tracking.py` | `point.x`: 중심 오차, `point.y`: confidence, `point.z`: 거리 | tracking 접근용 target 정보 |
| `/robot11/yolo/debug_image/compressed` | `sensor_msgs/msg/CompressedImage` | `animal_depth_detector_bytetrack.py` (`animal_depth_detector`) | rqt/Foxglove 등 확인 도구 | bbox가 그려진 JPEG frame | 발표용 탐지 화면 확인 |
| `/tracking_start` | `std_msgs/msg/Bool` | `patrol_node.py` (`patrol_signal_node`) | `patrol_tracking.py` (`patrol_tracking`) | `data: true` | 순찰 중 탐지 후 target 접근 시작 요청 |
| `/tracking_done` | `std_msgs/msg/Bool` | `patrol_tracking.py` (`patrol_tracking`) | `patrol_node.py` (`patrol_signal_node`) | `data: true` | 정지/소실 조건 기반 퇴치 완료 |
| `/tracking_failed` | `std_msgs/msg/Bool` | `patrol_tracking.py` (`patrol_tracking`) | `patrol_node.py` (`patrol_signal_node`) | `data: true` | target 접근 실패, 자동 재순찰 중단 |
| `/robot11/cmd_vel` | `geometry_msgs/msg/Twist` | `patrol_tracking.py` (`patrol_tracking`), Nav2 | AMR base | `linear.x`, `angular.z` | tracking 접근 중 직접 속도 제어 |
| `/dock_start` | `std_msgs/msg/Bool` | `patrol_node.py` (`patrol_signal_node`) | `amr_dock.py` (`amr_dock`) | `data: true` | 탐지 없이 2바퀴 순찰 성공 후 docking 요청 |
| `/dock_done` | `std_msgs/msg/Bool` | `amr_dock.py` (`amr_dock`) | `patrol_node.py` (`patrol_signal_node`) | `data: true` | docking 완료 알림 |
| `/patrol_cancel` | `std_msgs/msg/Bool` | `patrol_detection.py` (`patrol_detection`) | 이전 단순 cancel 방식 | `data: true` | legacy 단순 정지 테스트용 |

### 신호 흐름

| 순서 | 흐름 | 설명 |
| --- | --- | --- |
| 1 | `animal_depth_detector_bytetrack.py` -> `/robot11/animal_detected`, `/robot11/yolo/animal_target` | YOLO + Depth target 정보 지속 발행 |
| 2 | 수동 명령 -> `/undock_signal` -> `amr_undock.py` | 사용자가 `true`를 보내면 AMR undocking 준비 시작 |
| 3 | `amr_undock.py` -> `/patrol_start` -> `patrol_node.py` | dock 상태 확인, 초기 pose 설정, undocking 후 순찰 시작 신호 발행 |
| 4 | `patrol_node.py` -> Nav2 waypoint action | 설정된 waypoint를 2바퀴 순찰 |
| 5-A | 탐지 발생 -> `patrol_node.py` -> Nav2 `cancelTask()` | waypoint 순찰 중단 |
| 6-A | `patrol_node.py` -> `/tracking_start` -> `patrol_tracking.py` | target 접근 시작 요청 |
| 7-A | `patrol_tracking.py` -> `/robot11/cmd_vel` | target 지속 추적, 정지 거리 접근, 소실 시 마지막 방향 재탐색 |
| 8-A | target 정지 또는 소실 재탐색 완료 -> `patrol_tracking.py` -> `/tracking_done` -> `patrol_node.py` | 퇴치 완료 판정 |
| 9-A | `patrol_node.py` -> Nav2 waypoint action | waypoint 1번부터 2바퀴 순찰 재시작 |
| 10-A | 다시 탐지 발생 | tracking 접근과 순찰 재시작 반복 |
| 5-B | 탐지 없음 -> `patrol_node.py` -> `/dock_start` -> `amr_dock.py` | 2바퀴 순찰 성공 시 docking 요청 |
| 6-B | `amr_dock.py` -> docking -> `/dock_done` -> `patrol_node.py` | docking 수행 후 완료 신호 전달 |

### QoS 설정

| 적용 Topic | QoS | 이유 |
| --- | --- | --- |
| `/patrol_start` | `depth=1`, `RELIABLE`, `TRANSIENT_LOCAL` | 순찰 시작 신호가 한 번만 발행되므로 늦게 뜬 subscriber도 마지막 신호 수신 가능 |
| `/tracking_start` | `depth=1`, `RELIABLE`, `TRANSIENT_LOCAL` | tracking 시작 신호가 한 번만 발행되므로 tracking 노드가 마지막 신호 수신 가능 |
| `/tracking_done` | `depth=1`, `RELIABLE`, `TRANSIENT_LOCAL` | tracking 완료 신호가 한 번만 발행되므로 patrol_node가 마지막 신호 수신 가능 |
| `/tracking_failed` | `depth=1`, `RELIABLE`, `TRANSIENT_LOCAL` | tracking 실패 신호가 한 번만 발행되므로 patrol_node가 마지막 신호 수신 가능 |
| `/dock_start` | `depth=1`, `RELIABLE`, `TRANSIENT_LOCAL` | docking 요청 신호가 한 번만 발행되므로 amr_dock이 마지막 신호 수신 가능 |
| `/dock_done` | `depth=1`, `RELIABLE`, `TRANSIENT_LOCAL` | docking 완료 신호가 한 번만 발행되므로 patrol_node가 마지막 신호 수신 가능 |
| `/undock_signal` | 기본 subscription queue `10` | 외부 시작 신호 수신 |
| `/robot11/animal_detected` | 기본 subscription queue `10` | YOLO 탐지 상태 수신 |
| `/robot11/yolo/animal_target` | 기본 subscription queue `10` | YOLO target 중심 오차와 depth 수신 |
| `/robot11/oakd/rgb/image_raw/compressed` | `qos_profile_sensor_data` | 카메라 이미지 stream 수신 |
| `/robot11/oakd/stereo/image_raw` | `qos_profile_sensor_data` | depth image stream 수신 |

## 발표용 Pub/Sub 확인 순서

모든 새 터미널에서 먼저 아래 명령어를 실행합니다.

```bash
cd team_capybara
source /opt/ros/humble/setup.bash
source /etc/turtlebot4_discovery/setup.bash
export TURTLEBOT4_WS=${TURTLEBOT4_WS:-$HOME/turtlebot4_ws}
source "$TURTLEBOT4_WS/install/setup.bash"
source install/setup.bash
```

### 1. 전체 시스템 실행 중 노드 확인

터미널 1: 전체 시스템 실행

```bash
ros2 run amr farmguard_patrol_system
```

터미널 2: 현재 실행 중인 ROS 노드 확인

```bash
ros2 node list
```

확인할 노드:

```text
/animal_depth_detector
/patrol_tracking
/amr_dock
/patrol_signal_node
/amr_undock
```

`farmguard_patrol_system.py`는 ROS 노드가 아니라 다섯 개 노드를 실행하는 통합 실행 파일이므로 `ros2 node list`에는 보이지 않습니다.

### 2. Topic 목록 확인

```bash
ros2 topic list
```

확인할 topic:

```text
/undock_signal
/patrol_start
/robot11/animal_detected
/robot11/yolo/animal_target
/robot11/yolo/debug_image/compressed
/tracking_start
/tracking_done
/tracking_failed
/dock_start
/dock_done
```

### 3. Topic별 Publisher/Subscriber 연결 확인

```bash
ros2 topic info /undock_signal -v
ros2 topic info /patrol_start -v
ros2 topic info /robot11/animal_detected -v
ros2 topic info /robot11/yolo/animal_target -v
ros2 topic info /robot11/yolo/debug_image/compressed -v
ros2 topic info /tracking_start -v
ros2 topic info /tracking_done -v
ros2 topic info /dock_start -v
ros2 topic info /dock_done -v
```

### 4. `/undock_signal` 시작 신호 확인

터미널 3: echo

```bash
ros2 topic echo /undock_signal
```

터미널 4: publish

```bash
ros2 topic pub --once /undock_signal std_msgs/msg/Bool "{data: true}"
```

### 5. tracking 시작/완료 흐름 확인

실제 YOLO detector가 target을 발행 중일 때 유해동물이 보이면 아래 흐름이 나타납니다.

```text
/robot11/animal_detected=true
-> patrol_node.py가 Nav2 waypoint 취소
-> /tracking_start=true
-> patrol_tracking.py가 target 지속 추적/접근
-> target이 오래 정지하거나 한 바퀴 재탐색 후 미검출
-> /tracking_done=true
-> patrol_node.py가 waypoint 1번부터 재순찰
```

topic으로 확인하려면:

```bash
ros2 topic echo /tracking_start --qos-durability transient_local
ros2 topic echo /tracking_done --qos-durability transient_local
ros2 topic echo /tracking_failed --qos-durability transient_local
```

### 6. docking 흐름 확인

탐지 없이 2바퀴 순찰이 끝나면 아래 흐름이 나타납니다.

```text
patrol_node.py 2바퀴 순찰 완료
-> /dock_start=true
-> amr_dock.py가 docking 수행
-> /dock_done=true
-> patrol_node.py 종료
```

topic으로 확인하려면:

```bash
ros2 topic echo /dock_start --qos-durability transient_local
ros2 topic echo /dock_done --qos-durability transient_local
```
