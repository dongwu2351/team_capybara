from __future__ import annotations

"""Evaluate the deterministic herding controller under the baseline conditions.

This runner intentionally imports only the simulation/controller package used by
``run_500.py``.  It does not import ROS 2, Stable-Baselines3, or a learned model.
The trial generation protocol matches ``run_500_parallel.py --mode baseline``:

* one spawn centre at (2.8, 1.0), with the default 1.0 m spawn radius
* hunters initially at (0.22, 1.8) and (5.38, 1.8)
* seed 20260710 and 500 trials by default
* the same processed 5.6 m x 2.1 m map, controller, and simulation settings

All generated files are written below a separate output directory so the
existing baseline results are not overwritten.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from herding_control import (
    ControllerConfig,
    HerdingSupervisor,
    OccupancyMap,
    Point2D,
    Pose2D,
)
from herding_control.simulation import (
    InitialState,
    SimulationConfig,
    TrialSimulation,
    generate_initial_state,
)


SCENARIO = "spawn_near_(2.8,1.0)"
SPAWN_CENTER = np.array([2.8, 1.0], dtype=float)

_WORKER_MAP: OccupancyMap | None = None
_WORKER_SUPERVISOR: HerdingSupervisor | None = None
_WORKER_CONFIG: SimulationConfig | None = None
_WORKER_SIREN_START = "after-formation"


def _init_worker(
    processed_pgm: str, max_drive_time_s: float, siren_start: str
) -> None:
    """Load independent simulation state once in each worker process."""
    global _WORKER_MAP, _WORKER_SUPERVISOR, _WORKER_CONFIG, _WORKER_SIREN_START
    cv2.setNumThreads(0)
    _WORKER_MAP = OccupancyMap.from_pgm(processed_pgm, resolution=0.05)
    _WORKER_SUPERVISOR = HerdingSupervisor(
        _WORKER_MAP,
        ControllerConfig(
            exit_x_m=2.8,
            exit_y_m=0.0,
            hunter_spacing_m=1.2,
            hunter_radius_m=0.2,
        ),
    )
    _WORKER_CONFIG = SimulationConfig(max_drive_time_s=max_drive_time_s)
    _WORKER_SIREN_START = siren_start


def _expert_physical_action(simulation: TrialSimulation) -> np.ndarray:
    """Convert the rule-based pair targets to two robots' velocity commands."""
    poses = tuple(
        Pose2D(
            float(simulation.hunter_positions[index, 0]),
            float(simulation.hunter_positions[index, 1]),
            float(simulation.hunter_yaws[index]),
        )
        for index in range(2)
    )
    animal = Point2D(
        float(simulation.filtered_animal[0]),
        float(simulation.filtered_animal[1]),
    )
    pair_order = simulation.supervisor.plan_pair_orders(
        poses, animal, phase="active", plan_paths=False
    )
    action = np.zeros(4, dtype=float)
    for hunter_id, order in enumerate(pair_order.orders):
        position = simulation.hunter_positions[hunter_id]
        delta = np.array(
            [
                order.target_pose.x - position[0],
                order.target_pose.y - position[1],
            ],
            dtype=float,
        )
        distance = float(np.linalg.norm(delta))
        if distance < 0.03:
            continue
        desired_yaw = math.atan2(float(delta[1]), float(delta[0]))
        yaw_error = math.atan2(
            math.sin(desired_yaw - simulation.hunter_yaws[hunter_id]),
            math.cos(desired_yaw - simulation.hunter_yaws[hunter_id]),
        )
        offset = 2 * hunter_id
        action[offset] = min(
            simulation.config.hunter_speed_mps,
            distance / simulation.config.dt,
        ) * max(0.0, math.cos(yaw_error))
        action[offset + 1] = float(
            np.clip(
                3.0 * yaw_error,
                -simulation.config.hunter_angular_speed_radps,
                simulation.config.hunter_angular_speed_radps,
            )
        )
    return action


def _run_immediate_siren(simulation: TrialSimulation) -> dict[str, object]:
    """Start animal motion and siren at t=0 while both hunters drive normally."""
    midpoint = np.mean(simulation.hunter_positions, axis=0)
    away = simulation.animal_position - midpoint
    away_angle = math.atan2(float(away[1]), float(away[0]))
    simulation.reset_rl()
    heading_angle = math.atan2(
        float(simulation.animal_heading[1]), float(simulation.animal_heading[0])
    )
    simulation.initial_heading_offset_deg = math.degrees(
        math.atan2(
            math.sin(heading_angle - away_angle),
            math.cos(heading_angle - away_angle),
        )
    )
    success = False
    timeout = False
    while not success and not timeout:
        step_result = simulation.step_rl(_expert_physical_action(simulation))
        success = bool(step_result["success"])
        timeout = bool(not success and step_result["timeout"])

    initial_exit_distance = float(
        np.linalg.norm(
            simulation.initial_state.animal_position
            - np.array(
                [
                    simulation.supervisor.exit_position.x,
                    simulation.supervisor.exit_position.y,
                ]
            )
        )
    )
    final_exit_distance = float(
        np.linalg.norm(
            simulation.animal_position
            - np.array(
                [
                    simulation.supervisor.exit_position.x,
                    simulation.supervisor.exit_position.y,
                ]
            )
        )
    )
    net_displacement = float(
        np.linalg.norm(
            simulation.animal_position - simulation.initial_state.animal_position
        )
    )
    duration = max(simulation.drive_time_s, 1e-9)
    progress = max(0.0, initial_exit_distance - final_exit_distance)
    return {
        "success": success,
        "formation_failed": False,
        "timeout": timeout,
        "formation_time_s": 0.0,
        "drive_time_s": simulation.drive_time_s,
        "total_time_s": simulation.drive_time_s,
        "initial_heading_offset_deg": simulation.initial_heading_offset_deg,
        "animal_path_length_m": simulation.animal_path_length_m,
        "animal_average_path_speed_mps": simulation.animal_path_length_m / duration,
        "animal_net_speed_mps": net_displacement / duration,
        "animal_exit_progress_speed_mps": progress / duration,
        "animal_path_efficiency": net_displacement
        / max(simulation.animal_path_length_m, 1e-9),
        "animal_max_cross_track_m": simulation.animal_cross_track_max_m,
        "minimum_observed_turn_radius_m": simulation.minimum_turn_radius_observed_m,
        "wall_blocked_frames": simulation.wall_blocked_frames,
        "maximum_spacing_error_m": simulation.maximum_spacing_error_m,
        "minimum_normal_alignment": simulation.minimum_normal_alignment,
        "control_path_failures": simulation.control_path_failures,
        "quiet_visual_violation_frames": simulation.quiet_visual_violation_frames,
        "measurement_error_mean_m": simulation.measurement_error_sum
        / max(1, simulation.measurement_count),
        "measurement_error_max_m": simulation.measurement_error_max,
        "initial_animal_x": float(simulation.initial_state.animal_position[0]),
        "initial_animal_y": float(simulation.initial_state.animal_position[1]),
        "final_animal_x": float(simulation.animal_position[0]),
        "final_animal_y": float(simulation.animal_position[1]),
        "command_change_count": simulation.command_change_count,
        "hunter_collision_attempts": simulation.hunter_collision_attempts,
        "hunter_wall_collision_attempts": simulation.hunter_wall_collision_attempts,
    }


def _run_trial(task: tuple[int, float, float, int]) -> dict[str, object]:
    trial_index, animal_x, animal_y, simulation_seed = task
    if _WORKER_MAP is None or _WORKER_SUPERVISOR is None or _WORKER_CONFIG is None:
        raise RuntimeError("Worker was not initialized")

    # These are the exact hunter positions used by run_500_parallel.py's
    # baseline worker, rather than freshly sampling a second initial state.
    initial_state = InitialState(
        animal_position=np.array([animal_x, animal_y], dtype=float),
        hunter_positions=np.array(
            [[0.22, 1.8], [_WORKER_MAP.width_m - 0.22, 1.8]],
            dtype=float,
        ),
    )
    simulation = TrialSimulation(
        _WORKER_MAP,
        _WORKER_SUPERVISOR,
        initial_state,
        simulation_seed,
        _WORKER_CONFIG,
        save_history=False,
    )
    result = (
        _run_immediate_siren(simulation)
        if _WORKER_SIREN_START == "immediate"
        else simulation.run()
    )
    result.update(
        {
            "scenario": SCENARIO,
            "trial": trial_index,
            "simulation_seed": simulation_seed,
        }
    )
    return result


def _finite_stats(rows: list[dict[str, object]], field: str) -> dict[str, float | None]:
    values = np.asarray(
        [
            float(row[field])
            for row in rows
            if math.isfinite(float(row[field]))
        ],
        dtype=float,
    )
    if values.size == 0:
        return {"mean": None, "rms": None, "median": None}
    return {
        "mean": float(values.mean()),
        "rms": float(np.sqrt(np.mean(np.square(values)))),
        "median": float(np.median(values)),
    }


def _wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """Return a two-sided 95% Wilson interval as percentages."""
    if trials <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    margin = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials**2))
    margin /= denominator
    return 100.0 * (center - margin), 100.0 * (center + margin)


def _summarize(
    rows: list[dict[str, object]],
    *,
    seed: int,
    workers: int,
    runtime_s: float,
    source_pgm: Path,
    processed_pgm: Path,
    max_drive_time_s: float,
    siren_start: str,
) -> dict[str, object]:
    successes = [row for row in rows if bool(row["success"])]
    success_count = len(successes)
    ci_low, ci_high = _wilson_interval(success_count, len(rows))
    return {
        "algorithm": "deterministic herding_control.HerdingSupervisor",
        "source_entrypoint": "run_500.py",
        "robot_controller_scope": (
            "ROS/Nav2 goal executor only; not imported into the Monte Carlo simulation"
        ),
        "protocol": {
            "reference": "run_500_parallel.py --mode baseline",
            "scenario": SCENARIO,
            "spawn_center_m": [2.8, 1.0],
            "spawn_radius_m": 1.0,
            "hunter_initial_positions_m": [[0.22, 1.8], [5.38, 1.8]],
            "exit_m": [2.8, 0.0],
            "exit_success_size_m": 0.8,
            "max_drive_time_s": max_drive_time_s,
            "siren_start": siren_start,
            "formation_before_siren": siren_start == "after-formation",
            "seed": seed,
            "trials": len(rows),
        },
        "result": {
            "successes": success_count,
            "success_rate_percent": 100.0 * success_count / max(1, len(rows)),
            "success_rate_95_percent_wilson_ci": [ci_low, ci_high],
            "timeouts": sum(bool(row["timeout"]) for row in rows),
            "formation_failures": sum(bool(row["formation_failed"]) for row in rows),
            "path_plan_failures": sum(int(row["control_path_failures"]) for row in rows),
            "successful_total_time_s": _finite_stats(successes, "total_time_s"),
            "successful_drive_time_s": _finite_stats(successes, "drive_time_s"),
        },
        "execution": {
            "parallel_workers": workers,
            "runtime_s": runtime_s,
        },
        "map": {
            "source_pgm": str(source_pgm),
            "isolated_processed_pgm": str(processed_pgm),
            "width_m": 5.6,
            "height_m": 2.1,
            "resolution_m_per_px": 0.05,
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run only the deterministic herding algorithm under baseline conditions."
    )
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--max-drive-time-s", type=float, default=20.0)
    parser.add_argument(
        "--siren-start",
        choices=("after-formation", "immediate"),
        default="after-formation",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/herding_algorithm_same_conditions"),
    )
    args = parser.parse_args()
    if args.trials <= 0:
        parser.error("--trials must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.max_drive_time_s <= 0.0:
        parser.error("--max-drive-time-s must be positive")
    return args


def main() -> None:
    args = _parse_args()
    root = Path(__file__).resolve().parent
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    source_pgm = root / "clean_map.pgm"
    processed_pgm = output_dir / "clean_map_horizontal_center_exit.pgm"
    OccupancyMap.prepare_horizontal_map(
        source_pgm=source_pgm,
        output_pgm=processed_pgm,
        width_m=5.6,
        height_m=2.1,
        resolution=0.05,
        exit_center_x_m=2.8,
        exit_width_m=0.8,
        exit_side="bottom",
        simplify_rectangular_room=True,
    )

    occupancy_map = OccupancyMap.from_pgm(processed_pgm, resolution=0.05)
    supervisor = HerdingSupervisor(
        occupancy_map,
        ControllerConfig(
            exit_x_m=2.8,
            exit_y_m=0.0,
            hunter_spacing_m=1.2,
            hunter_radius_m=0.2,
        ),
    )
    simulation_config = SimulationConfig(max_drive_time_s=args.max_drive_time_s)
    rng = np.random.default_rng(args.seed)
    tasks: list[tuple[int, float, float, int]] = []
    for trial_index in range(1, args.trials + 1):
        initial_state = generate_initial_state(
            occupancy_map,
            supervisor,
            SPAWN_CENTER,
            rng,
            simulation_config,
        )
        simulation_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        tasks.append(
            (
                trial_index,
                float(initial_state.animal_position[0]),
                float(initial_state.animal_position[1]),
                simulation_seed,
            )
        )

    rows: list[dict[str, object]] = []
    started = time.perf_counter()
    total_batches = math.ceil(len(tasks) / args.batch_size)
    for batch_number, batch_start in enumerate(
        range(0, len(tasks), args.batch_size), start=1
    ):
        batch = tasks[batch_start : batch_start + args.batch_size]
        print(
            f"Batch {batch_number}/{total_batches}: trials "
            f"{batch_start + 1}-{batch_start + len(batch)}",
            flush=True,
        )
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(batch)),
            initializer=_init_worker,
            initargs=(
                str(processed_pgm),
                args.max_drive_time_s,
                args.siren_start,
            ),
        ) as executor:
            futures = [executor.submit(_run_trial, task) for task in batch]
            for future in as_completed(futures):
                rows.append(future.result())

    runtime_s = time.perf_counter() - started
    rows.sort(key=lambda row: int(row["trial"]))
    summary = _summarize(
        rows,
        seed=args.seed,
        workers=args.workers,
        runtime_s=runtime_s,
        source_pgm=source_pgm,
        processed_pgm=processed_pgm,
        max_drive_time_s=args.max_drive_time_s,
        siren_start=args.siren_start,
    )

    results_csv = output_dir / "results.csv"
    with results_csv.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_json = output_dir / "summary.json"
    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    result = summary["result"]
    print("=" * 72)
    print("Deterministic herding algorithm / same baseline conditions")
    print(
        f"success={result['successes']}/{args.trials} "
        f"({result['success_rate_percent']:.2f}%)"
    )
    ci = result["success_rate_95_percent_wilson_ci"]
    print(f"95% Wilson CI={ci[0]:.2f}%-{ci[1]:.2f}%")
    print(
        f"timeouts={result['timeouts']}, "
        f"formation_failures={result['formation_failures']}, "
        f"path_plan_failures={result['path_plan_failures']}"
    )
    print(f"runtime={runtime_s:.3f}s")
    print(f"results={results_csv}")
    print(f"summary={summary_json}")
    print("=" * 72)


if __name__ == "__main__":
    main()
