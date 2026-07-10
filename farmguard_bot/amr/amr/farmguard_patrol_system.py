#!/usr/bin/env python3
"""모듈화된 FarmGuard AMR 순찰 시스템 통합 실행 파일."""

import argparse
import os
import signal
import subprocess
import sys
import time


NODE_SPECS = [                                             # 실행할 하위 노드 목록
    (
        "animal_depth_detector",
        "amr.animal_depth_detector_bytetrack",
        "YOLO ByteTrack depth detector -> /robot11/animal_detected and target",
    ),
    (
        "patrol_tracking",
        "amr.patrol_tracking",
        "/tracking_start=true -> approach target -> /tracking_done=true",
    ),
    (
        "amr_dock",
        "amr.amr_dock",
        "/dock_start=true -> dock -> /dock_done=true",
    ),
    (
        "patrol_node",
        "amr.patrol_node",
        "/patrol_start=true -> patrol -> tracking repeat -> /dock_start=true",
    ),
    (
        "amr_undock",
        "amr.amr_undock",
        "/undock_signal=true -> initialize -> undock -> /patrol_start=true",
    ),
]

FLOW_STEPS = [                                             # --show-flow 출력용 전체 미션 흐름
    "1. animal_depth_detector publishes /robot11/animal_detected and /robot11/yolo/animal_target.",
    "2. patrol_tracking waits for /tracking_start.",
    "3. amr_dock waits for /dock_start.",
    "4. patrol_node waits for /patrol_start, detection, tracking result, and dock result.",
    "5. amr_undock waits for /undock_signal=true.",
    "6. Publish /undock_signal=true manually to start the mission.",
    "7. amr_undock initializes Nav2, undocks, then publishes /patrol_start=true.",
    "8. patrol_node drives the configured waypoints for 2 laps.",
    "9. If YOLO detects an animal during patrol, patrol_node cancels Nav2 and publishes /tracking_start=true.",
    "10. patrol_tracking continuously follows the target, searches once if it disappears, then decides repelled.",
    "11. patrol_tracking publishes /tracking_done=true, then patrol_node restarts from waypoint 1.",
    "12. If 2 laps finish without an active detection event, patrol_node publishes /dock_start=true.",
    "13. amr_dock docks the AMR, then publishes /dock_done=true.",
]

PATROL_NODE_NAME = "patrol_node"                           # 순찰 노드 종료 시 전체 시스템 종료 기준
STARTUP_DELAY_SEC = 0.5                                    # 노드 순차 실행을 위한 대기 시간
SHUTDOWN_TIMEOUT_SEC = 5.0                                 # 종료 신호 후 정상 종료 대기 최대 시간


def print_flow():                                          # 현재 시스템 실행 플로우 출력
    print("FarmGuard patrol flow:")
    for step in FLOW_STEPS:
        print(f"  {step}")


def start_node(name, module, description):                 # 파이썬 모듈 하나를 별도 프로세스로 실행
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")                # 로그 버퍼링 방지

    print(f"[start] {name}: {description}")
    return subprocess.Popen(
        [sys.executable, "-m", module],
        env=env,
    )


def stop_nodes(processes):                                 # 실행 중인 하위 노드 순차 종료
    for name, process in processes.items():                # 1차 종료: SIGINT 전달
        if process.poll() is None:
            print(f"[stop] sending SIGINT to {name}")
            process.send_signal(signal.SIGINT)

    deadline = time.monotonic() + SHUTDOWN_TIMEOUT_SEC

    for name, process in processes.items():                # 2차 종료: 정상 종료 대기 후 terminate
        if process.poll() is not None:
            continue

        remaining = max(0.0, deadline - time.monotonic())
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            print(f"[stop] terminating {name}")
            process.terminate()

    for name, process in processes.items():                # 3차 종료: 남은 프로세스 kill
        if process.poll() is not None:
            continue

        try:
            process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            print(f"[stop] killing {name}")
            process.kill()


def run_system():                                          # 감시 -> 순찰 -> undock 순차 실행과 상태 감시
    processes = {}

    try:
        for name, module, description in NODE_SPECS:       # patrol_start 발행 전 patrol_node 대기 보장
            process = start_node(name, module, description)
            processes[name] = process
            time.sleep(STARTUP_DELAY_SEC)

            return_code = process.poll()
            if return_code is not None:
                raise RuntimeError(
                    f"{name} exited during startup with code {return_code}"
                )

        print("[ready] publish /undock_signal=true to start the mission.")

        while True:                                        # 하위 프로세스 상태 지속 감시
            for name, process in list(processes.items()):
                return_code = process.poll()
                if return_code is None:
                    continue

                if name == PATROL_NODE_NAME:               # patrol_node 종료 시 나머지 보조 노드 함께 종료
                    print(
                        f"[done] {name} exited with code {return_code}. "
                        "Stopping remaining nodes."
                    )
                    return return_code

                raise RuntimeError(
                    f"{name} exited unexpectedly with code {return_code}"
                )

            time.sleep(0.5)

    except KeyboardInterrupt:                              # Ctrl+C 종료 처리
        print("[stop] keyboard interrupt received.")
        return 130

    finally:                                               # 하위 노드 전체 정리
        stop_nodes(processes)


def main():                                                # CLI 옵션 처리 후 플로우 출력 또는 전체 실행
    parser = argparse.ArgumentParser(
        description="Run the modular FarmGuard AMR patrol system."
    )
    parser.add_argument(
        "--show-flow",
        action="store_true",
        help="Print the patrol flow and exit.",
    )
    args = parser.parse_args()

    print_flow()

    if args.show_flow:
        return 0

    return run_system()


if __name__ == "__main__":
    raise SystemExit(main())
