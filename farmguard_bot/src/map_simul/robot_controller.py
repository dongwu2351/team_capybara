#!/usr/bin/env python3
"""
robot_controller.py (실행자)

designator.py 가 발행하는 /<ns>/flank_goal 을 받아 그대로
navigate_to_pose 에 전달하고, undock / 도킹 복귀(Dock)를 담당하는
로봇 1대 전용 노드. goal 좌표 계산은 하지 않는다.
undock/nav/dock 콜백과 백오프는 herding_coordinator_flangking.py 에서
그대로 이식했다.

SAFE_STOP 재출발 개선:
    designator가 발행하는 /<ns>/avoid_goal(PVO 조정 좌표, LOW에게만
    발행)을 저장해 두었다가, SAFE_STOP 해제 시 avoid_goal이 있고
    원래 flank_goal과 좌표가 다르면 그 회피 지점으로 먼저 이동
    (AVOIDING 상태)한 뒤, 도착 후 원래 flank_goal로 복귀한다.
    avoid_goal이 없으면(HIGH이거나 회피 미발행) 기존과 동일하게
    원래 goal로 바로 재출발한다.

주의: 두 PC에서 동시에 실행하므로 노드 이름 충돌 방지를 위해
반드시 -r __node:= 로 로봇별 이름을 다르게 지정할 것.

실행 예 (PC1, robot8):
    python3 robot_controller.py --ros-args \
        -r __node:=robot_controller_robot8 \
        -p robot_namespace:=robot8 -p peer_namespace:=robot11 \
        -p dock_x:=0.024 -p dock_y:=-4.6 -p dock_yaw:=-1.39633

실행 예 (PC2, robot11):
    python3 robot_controller.py --ros-args \
        -r __node:=robot_controller_robot11 \
        -p robot_namespace:=robot11 -p peer_namespace:=robot8 \
        -p dock_x:=-0.343 -p dock_y:=-0.0 -p dock_yaw:=0.0
"""

import math

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)

from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from std_msgs.msg import Bool

from irobot_create_msgs.action import Undock
from irobot_create_msgs.action import Dock
from irobot_create_msgs.msg import AudioNote, AudioNoteVector, DockStatus


UNDOCK_SIGNAL_TOPIC = '/undock_signal'
MISSION_COMPLETE_TOPIC = '/mission_complete'

# 복귀/도킹 실패 재시도 백오프 (재시도 폭주 방지)
MAX_UNDOCK_ATTEMPTS = 5
UNDOCK_BACKOFF_BASE_SEC = 1.0
UNDOCK_BACKOFF_CAP_SEC = 16.0

# 삐뽀삐뽀 경고음 (undock 완료 후 ~ 도킹 복귀 전 활성 구간 동안 루프 재생)
BEEP_NOTES_HZ = [880, 440, 880, 440]   # 삐-뽀-삐-뽀
BEEP_NOTE_SEC = 0.3                    # 음 하나 길이
# 4음 = 1.2초. 재생이 끝난 직후 다음 세트를 보내도록 약간의 여유를 둠.
BEEP_PERIOD_SEC = 1.3

# tower_world_detector / designator 발행 QoS(TRANSIENT_LOCAL)와 반드시 일치해야 함
LATCHED_QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
)

# dock_status 등 퍼블리셔 QoS가 어떻든 최대한 호환되게 구독하기 위한 프로파일
COMPAT_QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    durability=QoSDurabilityPolicy.VOLATILE,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
)


class RobotController(Node):
    """로봇 한 대의 undock / 네비게이션 / 도킹 복귀 상태 머신."""

    WAIT_SIGNAL = 'WAIT_SIGNAL'      # undock 신호 대기
    WAIT_UNDOCK = 'WAIT_UNDOCK'      # undock 액션 서버 준비 대기 / 전송 시도
    UNDOCKING = 'UNDOCKING'          # undock 결과 대기
    READY_TO_NAV = 'READY_TO_NAV'    # goal 전송 가능 상태
    NAVIGATING = 'NAVIGATING'        # goal 수행 중
    SAFE_STOP = 'SAFE_STOP'          # 로봇 간 안전거리 미만 -> 일시 정지
    AVOIDING = 'AVOIDING'            # 회피 지점(avoid_goal)으로 우회 중
    RETURNING_DOCK = 'RETURNING_DOCK'  # 완료 후 도킹 복귀 중
    DONE = 'DONE'                    # 도킹 완료 (최종 상태)

    def __init__(self):
        super().__init__('robot_controller')

        # [로봇별 값, --ros-args -p 로 반드시 덮어쓸 것: robot8/robot11 다름]
        self.declare_parameter('robot_namespace', 'robot8')
        self.declare_parameter('dock_x', 0.0248281)   # 실측 도킹 좌표 고정값 (robot8 기준)
        self.declare_parameter('dock_y', -4.7618)     # 실측 도킹 좌표 고정값 (robot8 기준)
        self.declare_parameter('dock_yaw', -1.39633)  # 실측 도킹 yaw 라디안 (robot8 기준)
        # [로봇별 값] robot8: peer=robot11 / robot11: peer=robot8
        self.declare_parameter('peer_namespace', 'robot11')
        self.declare_parameter('safe_dist', 0.5)       # designator와 동일 값 권장
        self.declare_parameter('yield_wait_sec', 0.1)  # high 재출발 전 대기

        ns = str(self.get_parameter('robot_namespace').value).strip('/')
        self.ns = f'/{ns}' if ns else ''
        self.tag = self.ns if self.ns else '(root)'
        self.dock_pose = (
            float(self.get_parameter('dock_x').value),
            float(self.get_parameter('dock_y').value),
            float(self.get_parameter('dock_yaw').value),
        )
        peer = str(self.get_parameter('peer_namespace').value).strip('/')
        self.safe_dist = float(self.get_parameter('safe_dist').value)
        self.yield_wait_sec = float(
            self.get_parameter('yield_wait_sec').value)

        self.state = self.WAIT_SIGNAL
        self.current_xy = None            # 자기 amcl (x, y)
        self.peer_xy = None               # 상대 로봇 amcl (x, y)
        self._safe_stop_entered_ns = 0    # SAFE_STOP 진입 시각 (ns)
        self._nav_goal_handle = None      # 진행 중 nav goal 취소용 핸들
        self.is_docked = None             # dock_status 미수신이면 None
        self.latest_goal = None           # designator가 보낸 마지막 flank_goal
        self.latest_avoid_goal = None     # designator가 보낸 마지막 avoid_goal (LOW만 수신)
        self._sent_goal_xy = None         # 마지막 전송한 goal 좌표 (중복 전송 방지)
        self._nav_seq = 0                 # 최신 goal 판별용 시퀀스
        self.mission_complete = False

        self._dock_attempts = 0           # 복귀/도킹 실패 횟수 (백오프용)
        self._retry_after_ns = 0          # 다음 복귀 재시도 가능 시각 (ns)
        self._return_inflight = False     # 복귀/도킹 액션 진행 중 여부

        self._beeping = False             # 경고음 재생 중 여부 (로그 전환용)

        self.undock_client = ActionClient(self, Undock, f'{self.ns}/undock')
        self.dock_client = ActionClient(self, Dock, f'{self.ns}/dock')
        self.nav_client = ActionClient(
            self, NavigateToPose, f'{self.ns}/navigate_to_pose',
        )

        self.audio_pub = self.create_publisher(
            AudioNoteVector, f'{self.ns}/cmd_audio', 10)
        self.beep_timer = self.create_timer(BEEP_PERIOD_SEC, self._beep_tick)

        self.create_subscription(
            Bool, UNDOCK_SIGNAL_TOPIC, self._undock_signal_cb, LATCHED_QOS)
        self.create_subscription(
            Bool, MISSION_COMPLETE_TOPIC, self._mission_complete_cb,
            LATCHED_QOS)
        self.create_subscription(
            PoseStamped, f'{self.ns}/flank_goal', self._flank_goal_cb,
            LATCHED_QOS)
        self.create_subscription(
            PoseStamped, f'{self.ns}/avoid_goal', self._avoid_goal_cb,
            LATCHED_QOS)
        self.create_subscription(
            DockStatus, f'{self.ns}/dock_status', self._dock_cb, COMPAT_QOS)
        self.create_subscription(
            PoseWithCovarianceStamped, f'{self.ns}/amcl_pose',
            lambda m: setattr(self, 'current_xy',
                              (m.pose.pose.position.x,
                               m.pose.pose.position.y)), 10)
        self.create_subscription(
            PoseWithCovarianceStamped, f'{self.ns}/amcl_pose',
            lambda m: self.get_logger().info(
                f'{self.tag}: 자기 위치 ({m.pose.pose.position.x:.2f}, '
                f'{m.pose.pose.position.y:.2f})',
                throttle_duration_sec=1.0), 10)
        self.create_subscription(
            PoseWithCovarianceStamped, f'/{peer}/amcl_pose',
            lambda m: setattr(self, 'peer_xy',
                              (m.pose.pose.position.x,
                               m.pose.pose.position.y)), 10)

        self.timer = self.create_timer(0.5, self._tick)

        self.get_logger().info(
            f'robot_controller 가동. 대상: {self.tag}, '
            f'도킹 좌표: ({self.dock_pose[0]:.2f}, {self.dock_pose[1]:.2f})'
        )

    # ---------------- 경고음 (삐뽀삐뽀) ----------------

    def _beep_tick(self):
        """활성 구간(undock 완료 후 ~ 도킹 복귀 전) 동안 경고음 세트를 반복 발행.
        상태가 구간을 벗어나면 발행을 멈춰 자연스럽게 소리가 꺼진다."""
        active = self.state in (self.READY_TO_NAV, self.NAVIGATING,
                                self.SAFE_STOP, self.AVOIDING)
        if active != self._beeping:
            self._beeping = active
            self.get_logger().info(
                f'{self.tag}: 경고음 {"시작" if active else "정지"} '
                f'(state={self.state})')
        if not active:
            return
        msg = AudioNoteVector()
        msg.append = False
        note_nanosec = int(BEEP_NOTE_SEC * 1e9)
        msg.notes = [
            AudioNote(frequency=hz,
                      max_runtime=Duration(sec=0, nanosec=note_nanosec))
            for hz in BEEP_NOTES_HZ
        ]
        self.audio_pub.publish(msg)

    # ---------------- 콜백 ----------------

    def _dock_cb(self, msg: DockStatus):
        self.is_docked = bool(msg.is_docked)

    def _undock_signal_cb(self, msg: Bool):
        if not msg.data or self.state != self.WAIT_SIGNAL:
            return
        self.get_logger().warn(f'{self.tag}: undock 신호 수신. 미션 시작.')
        self.state = self.WAIT_UNDOCK

    def _flank_goal_cb(self, msg: PoseStamped):
        """designator가 계산한 goal 수신: 저장 후, 주행 가능 상태면 즉시 전송."""
        self.latest_goal = msg
        if self.state in (self.READY_TO_NAV, self.NAVIGATING):
            self.try_send_nav_goal()

    def _avoid_goal_cb(self, msg: PoseStamped):
        """designator의 회피 좌표 수신: 저장만 하고 즉시 반응하지 않음.
        SAFE_STOP 해제 시 우회 지점으로 사용된다."""
        self.latest_avoid_goal = msg

    def _mission_complete_cb(self, msg: Bool):
        """완료 신호 수신: 도킹 복귀 예약 (_tick이 상태 전환 처리)."""
        if not msg.data or self.mission_complete:
            return
        self.mission_complete = True
        self.get_logger().warn(f'{self.tag}: 완료 신호 수신. 도킹 복귀 예정.')

    # ---------------- 메인 루프 ----------------

    def _tick(self):
        # 완료 후에는 도킹 복귀로 전환 (undock 콜백 경합 대비 매 tick 재확인)
        # AVOIDING/SAFE_STOP 중이라도 즉시 복귀 대상.
        if (self.mission_complete and
                self.state not in (self.WAIT_SIGNAL, self.WAIT_UNDOCK,
                                   self.RETURNING_DOCK, self.DONE)):
            self.state = self.RETURNING_DOCK

        self._check_safe_stop()

        if self.state == self.WAIT_UNDOCK:
            self.try_undock()
        elif self.state in (self.READY_TO_NAV, self.AVOIDING):
            # AVOIDING 포함: 액션 서버 미준비 등으로 회피 goal 전송이
            # 미뤄진 경우 재시도. 이미 전송됐으면 _sent_goal_xy 중복
            # 방지로 즉시 반환되므로 부작용 없음.
            self.try_send_nav_goal()
        elif self.state == self.RETURNING_DOCK:
            self.try_return_dock()

    def _check_safe_stop(self):
        """로봇 간 안전거리 판정: NAVIGATING/AVOIDING 정지 진입 / 재출발."""
        if self.current_xy is None or self.peer_xy is None:
            return
        dist = math.hypot(self.current_xy[0] - self.peer_xy[0],
                          self.current_xy[1] - self.peer_xy[1])

        if (self.state in (self.NAVIGATING, self.AVOIDING)
                and dist < self.safe_dist):
            self._nav_seq += 1  # 진행 중 goal 결과 무시
            if self._nav_goal_handle is not None:
                self._nav_goal_handle.cancel_goal_async()
            self.state = self.SAFE_STOP
            self._safe_stop_entered_ns = self.get_clock().now().nanoseconds
            self.get_logger().warn(
                f'{self.tag}: 상대와 {dist:.2f}m (<{self.safe_dist}m). '
                f'안전 정지.')
            return

        if self.state != self.SAFE_STOP:
            return
        # 양쪽 동일 규칙: yield_wait_sec 경과 후 재출발.
        # (거리 조건으로 막으면 둘 다 근접 정지 시 데드락 -> PVO가 goal을
        #  분리해 두므로 재출발 후 서로 다른 방향으로 벌어짐)
        waited = (self.get_clock().now().nanoseconds
                  - self._safe_stop_entered_ns) * 1e-9
        if waited < self.yield_wait_sec:
            return
        self._sent_goal_xy = None  # 동일 좌표 재전송 허용
        avoid = self.latest_avoid_goal
        if (avoid is not None and self.latest_goal is not None and
                (abs(avoid.pose.position.x
                     - self.latest_goal.pose.position.x) > 1e-6 or
                 abs(avoid.pose.position.y
                     - self.latest_goal.pose.position.y) > 1e-6)):
            # LOW: 원래 goal 대신 회피 지점으로 먼저 우회
            self.state = self.AVOIDING
            self.get_logger().warn(
                f'{self.tag}: 안전 정지 해제. 회피 지점으로 우회 출발.')
        else:
            # HIGH이거나 회피 좌표가 없으면 기존과 동일하게 재출발
            self.state = self.READY_TO_NAV
            self.get_logger().warn(f'{self.tag}: 안전 정지 해제. 재출발.')
        self.try_send_nav_goal()

    # ---------------- undock ----------------

    def try_undock(self):
        """WAIT_UNDOCK 상태에서 주기적으로 호출됨."""
        # 이미 undock 상태라고 확인되면 액션 생략
        if self.is_docked is False:
            self.get_logger().info(
                f'{self.tag}: 이미 undock 상태. undock 액션 생략.'
            )
            self.state = self.READY_TO_NAV
            return

        if not self.undock_client.server_is_ready():
            self.get_logger().warn(
                f'{self.tag}: undock 액션 서버 대기 중...',
                throttle_duration_sec=5.0,
            )
            return

        self.state = self.UNDOCKING
        self.get_logger().info(f'{self.tag}: undock 액션 전송')
        fut = self.undock_client.send_goal_async(Undock.Goal())
        fut.add_done_callback(self._undock_response_cb)

    def _undock_response_cb(self, fut):
        goal_handle = fut.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error(
                f'{self.tag}: undock goal 거부됨. 재시도 예정.'
            )
            self.state = self.WAIT_UNDOCK
            return
        result_fut = goal_handle.get_result_async()
        result_fut.add_done_callback(self._undock_result_cb)

    def _undock_result_cb(self, fut):
        try:
            result = fut.result().result
            docked = bool(result.is_docked)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'{self.tag}: undock 결과 오류: {exc}')
            docked = False

        if docked:
            self.get_logger().error(
                f'{self.tag}: undock 실패(여전히 도킹 상태). 재시도.'
            )
            self.state = self.WAIT_UNDOCK
        else:
            self.get_logger().info(f'{self.tag}: undock 완료.')
            self.state = self.READY_TO_NAV

    # ---------------- 네비게이션 (designator goal 전달) ----------------

    def try_send_nav_goal(self):
        """저장된 goal이 새 좌표면 navigate_to_pose에 그대로 전달.
        AVOIDING 상태면 avoid_goal을, 그 외엔 flank_goal을 전송한다."""
        target = (self.latest_avoid_goal if self.state == self.AVOIDING
                  else self.latest_goal)
        if target is None:
            return
        gx = target.pose.position.x
        gy = target.pose.position.y
        if (self._sent_goal_xy is not None and
                abs(gx - self._sent_goal_xy[0]) < 1e-6 and
                abs(gy - self._sent_goal_xy[1]) < 1e-6):
            return
        if not self.nav_client.server_is_ready():
            self.get_logger().warn(
                f'{self.tag}: navigate_to_pose 액션 서버 대기 중...',
                throttle_duration_sec=5.0,
            )
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = target

        self._nav_seq += 1
        seq = self._nav_seq
        self._sent_goal_xy = (gx, gy)
        if self.state != self.AVOIDING:
            self.state = self.NAVIGATING

        self.get_logger().info(
            f'{self.tag}: nav goal 전송 -> ({gx:.2f}, {gy:.2f})'
        )
        fut = self.nav_client.send_goal_async(goal_msg)
        fut.add_done_callback(lambda f, s=seq: self._nav_response_cb(f, s))

    def _nav_response_cb(self, fut, seq):
        goal_handle = fut.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error(f'{self.tag}: nav goal 거부됨.')
            if seq == self._nav_seq:
                self.state = self.READY_TO_NAV
            return
        if seq == self._nav_seq:
            self._nav_goal_handle = goal_handle  # SAFE_STOP 취소용
        result_fut = goal_handle.get_result_async()
        result_fut.add_done_callback(lambda f, s=seq: self._nav_result_cb(f, s))

    def _nav_result_cb(self, fut, seq):
        # 새 goal로 갱신(preempt)되며 종료된 이전 goal의 결과는 무시
        if seq != self._nav_seq:
            return
        status = fut.result().status
        if self.state == self.AVOIDING:
            # 회피 지점 nav 종료 -> 원래 flank_goal로 복귀
            if status == 4:  # STATUS_SUCCEEDED
                self.get_logger().warn(
                    f'{self.tag}: 회피 지점 도착. 원래 flank goal로 복귀.')
                self.latest_avoid_goal = None  # 다음 SAFE_STOP에서 새 회피 좌표 수신 대기
            else:
                self.get_logger().warn(
                    f'{self.tag}: 회피 nav 종료 status={status}. '
                    f'원래 goal로 복귀.')
            self.state = self.READY_TO_NAV
            self._sent_goal_xy = None
            self.try_send_nav_goal()
            return
        if status == 4:  # STATUS_SUCCEEDED
            self.get_logger().info(
                f'{self.tag}: goal 도착 (플랭크 지점).'
            )
        else:
            self.get_logger().warn(
                f'{self.tag}: nav 종료 status={status}. 좌표 갱신 시 재전송.'
            )
        self.state = self.READY_TO_NAV
        self._sent_goal_xy = None  # 종료 후 같은 goal 재수신 시 재전송 허용

    # ---------------- 도킹 복귀 (완료 후) ----------------

    def try_return_dock(self):
        """RETURNING_DOCK 상태에서 주기 호출: 도킹 좌표로 복귀 goal 전송."""
        if self._return_inflight:
            return
        if self._dock_attempts >= MAX_UNDOCK_ATTEMPTS:
            self.get_logger().error(
                f'{self.tag}: 도킹 복귀 {MAX_UNDOCK_ATTEMPTS}회 연속 실패. 중단.',
                throttle_duration_sec=10.0,
            )
            return
        if self.get_clock().now().nanoseconds < self._retry_after_ns:
            return
        if not self.nav_client.server_is_ready():
            self.get_logger().warn(
                f'{self.tag}: navigate_to_pose 액션 서버 대기 중...',
                throttle_duration_sec=5.0,
            )
            return

        gx, gy, yaw = self.dock_pose
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = gx
        goal_msg.pose.pose.position.y = gy
        goal_msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal_msg.pose.pose.orientation.w = math.cos(yaw / 2.0)

        self._nav_seq += 1  # 진행 중이던 플랭크 goal 결과 무시(새 goal이 preempt)
        self._return_inflight = True
        self.get_logger().info(
            f'{self.tag}: 도킹 복귀 goal 전송 -> ({gx:.2f}, {gy:.2f})'
        )
        fut = self.nav_client.send_goal_async(goal_msg)
        fut.add_done_callback(self._return_nav_response_cb)

    def _return_nav_response_cb(self, fut):
        goal_handle = fut.result()
        if goal_handle is None or not goal_handle.accepted:
            self._register_dock_failure('도킹 복귀 goal 거부됨.')
            return
        goal_handle.get_result_async().add_done_callback(
            self._return_nav_result_cb)

    def _return_nav_result_cb(self, fut):
        status = fut.result().status
        if status != 4:  # STATUS_SUCCEEDED 아님
            self._register_dock_failure(f'도킹 복귀 nav 실패 status={status}.')
            return
        if not self.dock_client.server_is_ready():
            self._register_dock_failure('dock 액션 서버 미준비.')
            return
        self.get_logger().info(
            f'{self.tag}: 복귀 지점 도착. dock 액션 전송.'
        )
        fut2 = self.dock_client.send_goal_async(Dock.Goal())
        fut2.add_done_callback(self._dock_response_cb)

    def _dock_response_cb(self, fut):
        goal_handle = fut.result()
        if goal_handle is None or not goal_handle.accepted:
            self._register_dock_failure('dock goal 거부됨.')
            return
        goal_handle.get_result_async().add_done_callback(self._dock_result_cb)

    def _dock_result_cb(self, fut):
        try:
            docked = bool(fut.result().result.is_docked)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'{self.tag}: dock 결과 오류: {exc}')
            docked = False
        if docked:
            self.state = self.DONE
            self.get_logger().info(f'{self.tag}: 도킹 완료. 미션 종료.')
        else:
            self._register_dock_failure('dock 실패(미도킹 상태).')

    def _register_dock_failure(self, msg):
        """복귀/도킹 실패 1회 기록, 지수 백오프 후 재시도 허용."""
        self._dock_attempts += 1
        wait = min(
            UNDOCK_BACKOFF_BASE_SEC * (2 ** (self._dock_attempts - 1)),
            UNDOCK_BACKOFF_CAP_SEC,
        )
        self._retry_after_ns = (
            self.get_clock().now().nanoseconds + int(wait * 1e9)
        )
        self._return_inflight = False
        self.get_logger().error(
            f'{self.tag}: {msg} ({self._dock_attempts}/{MAX_UNDOCK_ATTEMPTS}, '
            f'{wait:.0f}s 후 재시도)'
        )


def main():
    rclpy.init()
    node = RobotController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
