# FarmGuard AMR 순찰 실행 명령어

아래 명령어는 모두 ROS2 workspace 루트인 `team_capybara`에서 실행합니다.

```bash
cd /home/yoonsik/capybara/team_capybara
source /opt/ros/humble/setup.bash
```

## colcon build

```bash
cd /home/yoonsik/capybara/team_capybara
source /opt/ros/humble/setup.bash
colcon build --packages-select amr
source install/setup.bash
```

## 전체 시스템 한 번에 실행

일반적으로는 아래 명령어 하나로 모듈화된 순찰 시스템을 한 번에 실행합니다.

```bash
ros2 run amr farmguard_patrol_system
```

노드를 실제로 실행하지 않고 전체 플로우만 확인하려면 아래 명령어를 사용합니다.

```bash
ros2 run amr farmguard_patrol_system --show-flow
```

## 통합 테스트 파일 실행

`follow_wait_true.py`는 모듈화 전 전체 흐름을 한 파일로 확인하는 테스트 파일입니다.

```bash
cd /home/yoonsik/capybara/team_capybara
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run amr follow_wait_true
```

## 파이썬 파일별 개별 실행

개별 노드로 실행할 때는 터미널 5개를 열고 아래 순서대로 실행합니다.

터미널 1: YOLO + Depth 유해동물 탐지 노드

```bash
cd /home/yoonsik/capybara/team_capybara
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run amr animal_depth_detector
```

터미널 2: 유해동물 접근/퇴치 판정 노드

```bash
cd /home/yoonsik/capybara/team_capybara
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run amr patrol_tracking
```

터미널 3: AMR docking 노드

```bash
cd /home/yoonsik/capybara/team_capybara
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run amr amr_dock
```

터미널 4: waypoint 순찰 상태머신 노드

```bash
cd /home/yoonsik/capybara/team_capybara
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run amr patrol_node
```

터미널 5: AMR undocking 노드

```bash
cd /home/yoonsik/capybara/team_capybara
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run amr amr_undock
```

## 시작 신호와 탐지 테스트 신호

순찰 미션을 시작하려면 `/undock_signal` 토픽에 `true`를 보냅니다.

```bash
ros2 topic pub /undock_signal std_msgs/msg/Bool "{data: true}" --once
```

YOLO 없이 탐지 상태만 테스트하려면 `/robot11/animal_detected` 토픽에 `true`를 보냅니다.

```bash
ros2 topic pub /robot11/animal_detected std_msgs/msg/Bool "{data: true}" --once
```

단, 실제 tracking 접근까지 테스트하려면 `/robot11/yolo/animal_target`도 함께 들어와야 합니다. 이 target 토픽은 `animal_depth_detector_bytetrack.py`가 발행합니다.

## 실행 플로우

1. `animal_depth_detector_bytetrack.py`가 YOLO + Depth로 유해동물을 탐지합니다.
2. 탐지 결과를 `/robot11/animal_detected`, `/robot11/yolo/animal_target`으로 발행합니다.
3. `patrol_tracking.py`가 `/tracking_start`를 기다립니다.
4. `amr_dock.py`가 `/dock_start`를 기다립니다.
5. `patrol_node.py`가 `/patrol_start`, YOLO 탐지, tracking 결과, docking 결과를 기다립니다.
6. `amr_undock.py`가 `/undock_signal=true`를 기다립니다.
7. `/undock_signal=true`가 들어오면 `amr_undock.py`가 Nav2 초기화 후 undocking을 수행합니다.
8. undocking이 끝나면 `amr_undock.py`가 `/patrol_start=true`를 발행합니다.
9. `patrol_node.py`가 waypoint를 따라 2바퀴 순찰합니다.
10. 순찰 중 유해동물이 탐지되면 `patrol_node.py`가 Nav2 waypoint를 취소하고 `/tracking_start=true`를 발행합니다.
11. `patrol_tracking.py`가 target 중심 정렬, 첫 depth 고정, odom 기준 직진 접근을 수행합니다.
12. 유해동물이 화면에서 일정 시간 사라지면 `patrol_tracking.py`가 `/tracking_done=true`를 발행합니다.
13. `patrol_node.py`가 waypoint 1번부터 다시 2바퀴 순찰을 시작합니다.
14. 다시 유해동물이 탐지되면 tracking 접근과 순찰 재시작을 반복합니다.
15. 탐지 없이 2바퀴 순찰이 끝나면 `patrol_node.py`가 `/dock_start=true`를 발행합니다.
16. `amr_dock.py`가 docking을 수행하고 `/dock_done=true`를 발행합니다.
17. `patrol_node.py`가 `/dock_done=true`를 확인하고 종료합니다.

## 아키텍처와 Pub/Sub 확인

아키텍처 표, Topic Pub/Sub 구성, 발표용 topic 확인 순서는 아래 문서로 분리했습니다.

- [patrol_architecture.md](patrol_architecture.md)

## 파일 역할

- `farmguard_patrol_system.py`: `animal_depth_detector`, `patrol_tracking`, `amr_dock`, `patrol_node`, `amr_undock`를 한 번에 실행하는 통합 실행 파일입니다.
- `animal_depth_detector_bytetrack.py`: OAK-D RGB/Depth와 YOLO ByteTrack으로 유해동물을 탐지하고 target depth를 발행합니다.
- `patrol_tracking.py`: `/tracking_start=true`를 받으면 target에 접근하고, 화면에서 사라진 상태가 유지되면 `/tracking_done=true`를 발행합니다.
- `amr_undock.py`: `/undock_signal=true`를 기다렸다가 Nav2 초기화, undocking, `/patrol_start=true` 발행을 수행합니다.
- `patrol_node.py`: `/patrol_start=true`를 받으면 waypoint 순찰을 수행하고, 탐지 시 tracking을 호출하며, 탐지 없이 2바퀴 완료 시 `/dock_start=true`를 발행합니다.
- `amr_dock.py`: `/dock_start=true`를 받으면 docking을 수행하고 `/dock_done=true`를 발행합니다.
- `patrol_detection.py`: 이전 단순 cancel 방식 테스트용 노드입니다. 현재 tracking 반복 플로우에서는 기본 실행 대상이 아닙니다.
- `patrol_waypoints_config.py`: waypoint, topic 이름, tracking 상수를 모아둔 설정 파일입니다. 직접 실행하지 않습니다.
