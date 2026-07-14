from __future__ import annotations

"""Evaluate exit (0,0) with fixed hunter spawns on the horizontal map."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path
import time

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from herding_control import ControllerConfig, HerdingSupervisor, OccupancyMap, Point2D
from herding_control.planner import astar_path
from herding_control.simulation import InitialState, SimulationConfig, TrialSimulation
from run_rule_based_scenario_comparison import (
    HerdingEnv,
    _expert_transformer_action,
    _time_table,
    _wilson,
    _write_csv,
)


EXIT_POINT = np.array([0.0, 0.0], dtype=float)
EXIT_TARGET = np.array([0.4, 0.4], dtype=float)
SUCCESS_SIZE_M = 0.8
NORMAL_CENTER = np.array([2.8, 1.0], dtype=float)
FIXED_HUNTERS = np.array([[0.2, 1.8], [5.4, 1.8]], dtype=float)
ACTIVE_CORNER_IDS = (1, 2, 3)  # Exclude bottom_left because it contains exit (0,0).


class BoundaryRecoverySimulation(TrialSimulation):
    """Allow an exact boundary spawn to move only toward greater clearance."""

    def _move_hunters_rl(self, action: np.ndarray) -> tuple[int, int]:
        command = np.asarray(action, dtype=float).reshape(4)
        linear = np.clip(command[[0, 2]], 0.0, self.config.hunter_speed_mps)
        angular = np.clip(
            command[[1, 3]],
            -self.config.hunter_angular_speed_radps,
            self.config.hunter_angular_speed_radps,
        )
        proposed_yaws = self.hunter_yaws + angular * self.config.dt
        directions = np.column_stack((np.cos(proposed_yaws), np.sin(proposed_yaws)))
        proposed = self.hunter_positions + directions * linear[:, None] * self.config.dt

        wall_attempts = 0
        valid = np.ones(2, dtype=bool)
        for hunter_id, position in enumerate(proposed):
            point = Point2D(float(position[0]), float(position[1]))
            if self.map.is_free(point, self.config.hunter_radius_m):
                continue
            current = Point2D(
                float(self.hunter_positions[hunter_id, 0]),
                float(self.hunter_positions[hunter_id, 1]),
            )
            # The requested x=5.4 spawn is analytically tangent to the 5.6 m
            # wall but conservative raster inflation reports 0.15 m clearance.
            # Permit only steps that monotonically increase clearance until the
            # standard 0.2 m inflated-free condition becomes true.
            improves_clearance = (
                self.map.clearance_m(point) > self.map.clearance_m(current) + 1e-9
            )
            if not improves_clearance:
                valid[hunter_id] = False
                wall_attempts += 1

        collision_attempts = 0
        candidate_pair = np.where(valid[:, None], proposed, self.hunter_positions)
        if float(np.linalg.norm(candidate_pair[1] - candidate_pair[0])) < 2.0 * self.config.hunter_radius_m:
            valid[:] = False
            collision_attempts = 1

        self.hunter_positions[valid] = proposed[valid]
        self.hunter_yaws = proposed_yaws
        self.hunter_wall_collision_attempts += wall_attempts
        self.hunter_collision_attempts += collision_attempts
        spacing = float(np.linalg.norm(self.hunter_positions[1] - self.hunter_positions[0]))
        spacing_error = abs(spacing - self.config.hunter_spacing_m)
        self.maximum_spacing_error_m = max(self.maximum_spacing_error_m, spacing_error)
        self.spacing_error_sum_m += spacing_error
        self.rl_step_count += 1
        return wall_attempts, collision_attempts


class Exit00FixedSpawnEnv(HerdingEnv):
    """Existing corner-opening environment with parameterized exit/spawns."""

    def __init__(
        self, pgm_path: str, *, scenario: str, timeout_s: float,
        record_history: bool = False,
    ) -> None:
        super().__init__(pgm_path, scenario=scenario, record_history=record_history)
        self.NORMAL_TIMEOUT_S = timeout_s
        self.CORNER_TIMEOUT_S = timeout_s
        self.supervisor = HerdingSupervisor(
            self.map,
            ControllerConfig(
                exit_x_m=0.0,
                exit_y_m=0.0,
                hunter_spacing_m=1.2,
                hunter_radius_m=0.2,
            ),
        )
        self.config.hunter_spawn_clearance_m = 0.2
        self.exit_layer.fill(0)
        for row in range(self.map.height_px):
            for col in range(self.map.width_px):
                point = self.map.grid_to_world(row, col)
                if 0.0 <= point.x <= SUCCESS_SIZE_M and 0.0 <= point.y <= SUCCESS_SIZE_M:
                    self.exit_layer[row, col] = 255

    def _success(self) -> bool:
        if self.simulation is None:
            return False
        x, y = self.simulation.animal_position
        return bool(0.0 <= x <= SUCCESS_SIZE_M and 0.0 <= y <= SUCCESS_SIZE_M)

    def _normal_initial_state(self, rng: np.random.Generator) -> InitialState:
        for _ in range(2000):
            radius = self.config.animal_spawn_radius_m * math.sqrt(float(rng.random()))
            angle = 2.0 * math.pi * float(rng.random())
            animal = NORMAL_CENTER + radius * np.array(
                [math.cos(angle), math.sin(angle)], dtype=float
            )
            point = Point2D(float(animal[0]), float(animal[1]))
            if not self.map.is_free(point, self.config.animal_radius_m):
                continue
            if 0.0 <= animal[0] <= SUCCESS_SIZE_M and 0.0 <= animal[1] <= SUCCESS_SIZE_M:
                continue
            if np.min(np.linalg.norm(FIXED_HUNTERS - animal[None, :], axis=1)) < 0.8:
                continue
            return InitialState(animal_position=animal, hunter_positions=FIXED_HUNTERS.copy())
        raise RuntimeError("Failed to generate normal initial state")

    def _corner_initial_state_fixed(
        self, rng: np.random.Generator, corner_id: int
    ) -> InitialState:
        left = corner_id in (0, 2)
        bottom = corner_id in (0, 1)
        corner = np.array(
            [0.0 if left else self.map.width_m, 0.0 if bottom else self.map.height_m]
        )
        inward_x = 1.0 if left else -1.0
        animal = np.array(
            [
                rng.uniform(0.20, 0.45) if left else self.map.width_m - rng.uniform(0.20, 0.45),
                rng.uniform(0.20, 0.45) if bottom else self.map.height_m - rng.uniform(0.20, 0.45),
            ],
            dtype=float,
        )
        self.corner_position = corner
        self.opening_hunter_id = 0
        self.opening_direction = np.array([inward_x, 0.0], dtype=float)
        self.previous_corner_distance = float(np.linalg.norm(animal - corner))
        return InitialState(animal_position=animal, hunter_positions=FIXED_HUNTERS.copy())

    def _reset_state_fields(self) -> None:
        self.corner_position = None
        self.corner_id = None
        self.corner_active = False
        self.corner_episode_latched = False
        self.corner_detected_time_s = None
        self.corner_release_time_s = None
        self.corner_escape_complete = False
        self.corner_escape_trigger_count = 0
        self.corner_escape_cooldown_steps = 0
        self.corner_escape_success_awarded = False
        self.corner_escape_awarded = False
        self.corner_escape_reference_distance = 0.0
        self.previous_corner_distance = 0.0
        self.opening_hunter_id = 0
        self.opening_steps_remaining = 0
        self.opening_target = None
        self.opening_waypoints = []
        self.opening_waypoint_index = 0
        self.opening_started_time_s = None
        self.opening_start_exit_distance = 0.0
        self.opening_total_steps = 0
        self.opening_imitation_error_sum = 0.0
        self.opening_imitation_error_count = 0
        self.corner_terminal_time_reward = 0.0
        self.safety_projection_count = 0
        self.spacing_accuracy_reward_sum = 0.0
        self.spacing_within_tolerance_steps = 0
        self.spacing_reward_steps = 0
        self.exit_distance_window = []

    def reset_rule_based(
        self, *, episode_seed: int, corner_id: int | None
    ) -> dict[str, object]:
        self._reset_state_fields()
        rng = np.random.default_rng(episode_seed)
        if self.scenario == "corner":
            if corner_id is None:
                raise ValueError("corner_id is required for corner scenario")
            initial_state = self._corner_initial_state_fixed(rng, corner_id)
        else:
            initial_state = self._normal_initial_state(rng)
        simulation_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        self.simulation = BoundaryRecoverySimulation(
            self.map,
            self.supervisor,
            initial_state,
            simulation_seed,
            self.config,
            save_history=self.record_history,
        )
        if self.scenario == "corner":
            self.simulation.hunter_yaws[0] = math.atan2(
                self.opening_direction[1], self.opening_direction[0]
            )
            delta = initial_state.animal_position - initial_state.hunter_positions[1]
            self.simulation.hunter_yaws[1] = math.atan2(float(delta[1]), float(delta[0]))
        self.simulation.reset_rl()
        self.trajectory = []
        self._record_trajectory()
        self._update_corner_state(self.simulation.filtered_animal)
        if self.corner_active:
            self._start_corner_escape()
        return {
            "simulation_seed": simulation_seed,
            "initial_inside_success_area": self._success(),
        }

    def _animal_exit_route_direction(self, animal: np.ndarray) -> np.ndarray:
        start = Point2D(float(animal[0]), float(animal[1]))
        goal = Point2D(float(EXIT_TARGET[0]), float(EXIT_TARGET[1]))
        try:
            path = astar_path(
                self.map,
                start,
                goal,
                inflation_radius_m=max(0.0, self.config.animal_radius_m),
            )
        except RuntimeError:
            path = []
        for waypoint in path[1:]:
            delta = np.array([waypoint.x - animal[0], waypoint.y - animal[1]])
            norm = float(np.linalg.norm(delta))
            if norm >= 0.08:
                return delta / norm
        direct = EXIT_TARGET - animal
        norm = float(np.linalg.norm(direct))
        return direct / norm if norm > 1e-9 else np.array([1.0, 0.0])

    def _start_corner_escape(self) -> None:
        if (
            self.simulation is None
            or not self.corner_episode_latched
            or self.corner_escape_complete
            or self.opening_steps_remaining > 0
            or self.corner_escape_cooldown_steps > 0
        ):
            return
        animal = self.simulation.filtered_animal.copy()
        hunters = self.simulation.hunter_positions
        direction = self._animal_exit_route_direction(animal)
        distance = float(np.linalg.norm(EXIT_TARGET - animal))
        relative = hunters - animal
        scores = relative @ direction - 0.25 * np.abs(
            relative[:, 0] * direction[1] - relative[:, 1] * direction[0]
        )
        self.opening_hunter_id = int(np.argmax(scores))
        other = hunters[1 - self.opening_hunter_id]
        current = hunters[self.opening_hunter_id]
        angles = np.linspace(-math.pi, math.pi, 72, endpoint=False)
        candidates = [
            other + self.config.hunter_spacing_m * np.array([math.cos(a), math.sin(a)])
            for a in angles
        ]

        def score(target: np.ndarray) -> float:
            point = Point2D(float(target[0]), float(target[1]))
            if not self.map.is_free(point, self.config.hunter_radius_m):
                return -1e6
            if float(np.linalg.norm(target - animal)) < 0.35:
                return -1e6
            rel = target - animal
            corridor_offset = abs(float(rel[0] * direction[1] - rel[1] * direction[0]))
            blocks_forward = max(0.0, float(np.dot(rel, direction)))
            movement = float(np.linalg.norm(target - current))
            return 3.0 * corridor_offset - blocks_forward - 0.15 * movement

        target = max(candidates, key=score)
        if score(target) <= -1e5:
            perpendicular = np.array([-direction[1], direction[0]], dtype=float)
            fallback = other + self.config.hunter_spacing_m * perpendicular
            free = self.map.nearest_free(
                Point2D(float(fallback[0]), float(fallback[1])),
                radius_m=self.config.hunter_radius_m,
            )
            target = np.array([free.x, free.y], dtype=float)
        self.opening_target = target
        try:
            path = astar_path(
                self.map,
                Point2D(float(current[0]), float(current[1])),
                Point2D(float(target[0]), float(target[1])),
                inflation_radius_m=self.config.hunter_radius_m,
            )
        except RuntimeError:
            path = []
        self.opening_waypoints = [
            np.array([point.x, point.y], dtype=float)
            for point in path
            if float(np.linalg.norm(np.array([point.x, point.y]) - current)) >= 0.05
        ] or [target.copy()]
        self.opening_waypoint_index = 0
        self.opening_steps_remaining = int(round(self.OPENING_MAX_TIME_S / self.config.dt))
        self.opening_started_time_s = self.simulation.drive_time_s
        if self.corner_escape_trigger_count == 0:
            self.corner_escape_reference_distance = distance
        self.opening_start_exit_distance = distance
        self.corner_escape_trigger_count += 1

    @staticmethod
    def _normalized_to_physical(action: np.ndarray, config: SimulationConfig) -> np.ndarray:
        normalized = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        return np.array(
            [
                (normalized[0] + 1.0) * 0.5 * config.hunter_speed_mps,
                normalized[1] * config.hunter_angular_speed_radps,
                (normalized[2] + 1.0) * 0.5 * config.hunter_speed_mps,
                normalized[3] * config.hunter_angular_speed_radps,
            ]
        )

    def step_rule_based(self) -> tuple[bool, bool]:
        if self.simulation is None:
            raise RuntimeError("reset_rule_based must be called first")
        self._update_corner_state(self.simulation.filtered_animal)
        if self.corner_escape_cooldown_steps > 0:
            self.corner_escape_cooldown_steps -= 1
        if (
            self.opening_steps_remaining <= 0
            and self.corner_escape_cooldown_steps <= 0
            and self.corner_episode_latched
            and not self.corner_escape_complete
        ):
            self._start_corner_escape()
        opening = self.opening_steps_remaining > 0
        action = (
            self._corner_escape_action()
            if opening
            else self._normalized_to_physical(
                _expert_transformer_action(self), self.config
            )
        )
        result = self.simulation.step_rl(action)
        self._record_trajectory()
        success = self._success()
        self._update_corner_state(self.simulation.filtered_animal)
        filtered_distance = float(
            np.linalg.norm(self.simulation.filtered_animal - EXIT_TARGET)
        )
        if opening:
            self.opening_total_steps += 1
            self.opening_steps_remaining -= 1
            escaped = bool(
                not self.corner_active
                and self.corner_escape_reference_distance - filtered_distance
                >= self.OPENING_EXIT_PROGRESS_M
            )
            if escaped:
                self._finish_corner_opening(escaped=True)
            elif self.opening_steps_remaining <= 0:
                self._finish_corner_opening(escaped=False)
        elif (
            self.corner_episode_latched
            and not self.corner_escape_complete
            and not self.corner_active
            and self.corner_escape_reference_distance - filtered_distance
            >= self.OPENING_EXIT_PROGRESS_M
        ):
            self._finish_corner_opening(escaped=True)
        timeout = bool(
            not success and self.simulation.drive_time_s >= self.NORMAL_TIMEOUT_S
        )
        return success, timeout

    def metrics(
        self, *, success: bool, timeout: bool, trial: int, episode_seed: int,
        forced_corner: str | None, initial_inside_success_area: bool,
        simulation_seed: int,
    ) -> dict[str, object]:
        if self.simulation is None:
            raise RuntimeError("No simulation")
        sim = self.simulation
        initial_distance = float(np.linalg.norm(sim.initial_state.animal_position - EXIT_TARGET))
        final_distance = float(np.linalg.norm(sim.animal_position - EXIT_TARGET))
        duration = max(sim.drive_time_s, sim.config.dt)
        return {
            "scenario": self.scenario,
            "success": success,
            "timeout": timeout,
            "total_time_s": sim.drive_time_s,
            "drive_time_s": sim.drive_time_s,
            "trial": trial,
            "episode_seed": episode_seed,
            "simulation_seed": simulation_seed,
            "forced_corner_id": forced_corner,
            "initial_inside_success_area": initial_inside_success_area,
            "corner_episode_latched": self.corner_episode_latched,
            "corner_escape_success": (
                self.corner_escape_complete if self.corner_episode_latched else None
            ),
            "corner_escape_trigger_count": self.corner_escape_trigger_count,
            "initial_animal_x": float(sim.initial_state.animal_position[0]),
            "initial_animal_y": float(sim.initial_state.animal_position[1]),
            "final_animal_x": float(sim.animal_position[0]),
            "final_animal_y": float(sim.animal_position[1]),
            "hunter_1_initial_x": float(sim.initial_state.hunter_positions[0, 0]),
            "hunter_1_initial_y": float(sim.initial_state.hunter_positions[0, 1]),
            "hunter_2_initial_x": float(sim.initial_state.hunter_positions[1, 0]),
            "hunter_2_initial_y": float(sim.initial_state.hunter_positions[1, 1]),
            "animal_exit_progress_speed_mps": max(0.0, initial_distance - final_distance) / duration,
            "wall_blocked_frames": sim.wall_blocked_frames,
            "hunter_collision_attempts": sim.hunter_collision_attempts,
            "hunter_wall_collision_attempts": sim.hunter_wall_collision_attempts,
            "maximum_spacing_error_m": sim.maximum_spacing_error_m,
        }


_WORKER_ENV: Exit00FixedSpawnEnv | None = None


def _init_worker(pgm_path: str, scenario: str, timeout_s: float) -> None:
    global _WORKER_ENV
    cv2.setNumThreads(0)
    _WORKER_ENV = Exit00FixedSpawnEnv(
        pgm_path, scenario=scenario, timeout_s=timeout_s, record_history=False
    )
    _WORKER_ENV._observation = lambda measured: np.empty(0, dtype=np.uint8)


def _run_episode(task: tuple[int, int, int | None]) -> dict[str, object]:
    trial, episode_seed, corner_id = task
    if _WORKER_ENV is None:
        raise RuntimeError("Worker was not initialized")
    reset_info = _WORKER_ENV.reset_rule_based(
        episode_seed=episode_seed, corner_id=corner_id
    )
    success = bool(reset_info["initial_inside_success_area"])
    timeout = False
    while not success and not timeout:
        success, timeout = _WORKER_ENV.step_rule_based()
    corner_name = (
        HerdingEnv.CORNER_NAMES[corner_id] if corner_id is not None else None
    )
    return _WORKER_ENV.metrics(
        success=success,
        timeout=timeout,
        trial=trial,
        episode_seed=episode_seed,
        forced_corner=corner_name,
        initial_inside_success_area=bool(reset_info["initial_inside_success_area"]),
        simulation_seed=int(reset_info["simulation_seed"]),
    )


def _run_scenario(
    *, pgm_path: Path, output_dir: Path, scenario: str, episodes: int,
    seed: int, timeout_s: float, workers: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            index + 1,
            seed + index + (1_000_000 if scenario == "corner" else 0),
            ACTIVE_CORNER_IDS[index % len(ACTIVE_CORNER_IDS)]
            if scenario == "corner"
            else None,
        )
        for index in range(episodes)
    ]
    rows: list[dict[str, object]] = []
    started = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(pgm_path), scenario, timeout_s),
    ) as executor:
        futures = [executor.submit(_run_episode, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if completed % 100 == 0:
                print(f"[{scenario}] {completed}/{episodes}", flush=True)
    rows.sort(key=lambda row: int(row["trial"]))
    runtime = time.perf_counter() - started
    successes = sum(bool(row["success"]) for row in rows)
    time_rows = _time_table(rows, scenario, timeout_s, 10.0)
    successful_times = np.asarray(
        [float(row["total_time_s"]) for row in rows if bool(row["success"])],
        dtype=float,
    )
    per_corner: dict[str, dict[str, int | float]] = {}
    if scenario == "corner":
        for corner_id in ACTIVE_CORNER_IDS:
            name = HerdingEnv.CORNER_NAMES[corner_id]
            selected = [row for row in rows if row["forced_corner_id"] == name]
            count = sum(bool(row["success"]) for row in selected)
            per_corner[name] = {
                "trials": len(selected),
                "successes": count,
                "success_rate_percent": 100.0 * count / len(selected),
                "initial_inside_success_area": sum(
                    bool(row["initial_inside_success_area"]) for row in selected
                ),
            }
    summary: dict[str, object] = {
        "scenario": scenario,
        "trials": episodes,
        "exit_point_m": [0.0, 0.0],
        "success_area_m": {"x": [0.0, 0.8], "y": [0.0, 0.8]},
        "fixed_hunter_spawns_m": FIXED_HUNTERS.tolist(),
        "immediate_siren": True,
        "timeout_s": timeout_s,
        "successes": successes,
        "success_rate_percent": 100.0 * successes / episodes,
        "success_rate_95_percent_wilson_ci": _wilson(successes, episodes),
        "timeouts": sum(bool(row["timeout"]) for row in rows),
        "initial_inside_success_area": sum(
            bool(row["initial_inside_success_area"]) for row in rows
        ),
        "algorithmic_successes_after_excluding_initial_inside": sum(
            bool(row["success"]) and not bool(row["initial_inside_success_area"])
            for row in rows
        ),
        "successful_time_mean_s": float(successful_times.mean()) if successful_times.size else None,
        "successful_time_median_s": float(np.median(successful_times)) if successful_times.size else None,
        "runtime_s": runtime,
        "excluded_spawn_corners": (
            ["bottom_left"] if scenario == "corner" else []
        ),
        "per_corner": per_corner,
    }
    _write_csv(output_dir / "results.csv", rows)
    _write_csv(output_dir / "success_rate_by_10s.csv", time_rows)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary, time_rows


def _plot_success_results(
    output_root: Path,
    normal: dict[str, object], corner: dict[str, object],
    normal_time: list[dict[str, object]], corner_time: list[dict[str, object]],
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    labels = ["Center spawn\n60s", "Corner spawn\n120s"]
    values = [float(normal["success_rate_percent"]), float(corner["success_rate_percent"])]
    bars = ax.bar(labels, values, color=["tab:blue", "tab:orange"])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.0, f"{value:.1f}%", ha="center")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Exit (0,0), fixed hunter spawns: 1,000-trial success rate")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_root / "overall_success_rate.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for label, rows, color in (
        ("Center spawn", normal_time, "tab:blue"),
        ("Corner spawn", corner_time, "tab:orange"),
    ):
        x = [0.0] + [float(row["interval_end_s"]) for row in rows]
        y = [0.0] + [float(row["cumulative_success_rate_percent"]) for row in rows]
        ax.step(x, y, where="post", linewidth=2.2, marker="o", label=label, color=color)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel("Cumulative success rate (%)")
    ax.set_title("Cumulative success rate by elapsed time")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_root / "cumulative_success_rate.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_fastest_path(
    *, pgm_path: Path, scenario: str, timeout_s: float,
    row: dict[str, str], output: Path,
) -> None:
    env = Exit00FixedSpawnEnv(
        str(pgm_path), scenario=scenario, timeout_s=timeout_s, record_history=True
    )
    corner_name = row.get("forced_corner_id") or ""
    corner_id = HerdingEnv.CORNER_NAMES.index(corner_name) if corner_name else None
    reset = env.reset_rule_based(
        episode_seed=int(row["episode_seed"]), corner_id=corner_id
    )
    success = bool(reset["initial_inside_success_area"])
    timeout = False
    while not success and not timeout:
        success, timeout = env.step_rule_based()
    animal = np.vstack([np.asarray(item["animal"]) for item in env.trajectory])
    hunters = np.stack([np.asarray(item["hunters"]) for item in env.trajectory])
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.imshow(
        np.flipud(env.map.image), cmap="gray", origin="lower",
        extent=(0, env.map.width_m, 0, env.map.height_m), alpha=0.55,
    )
    ax.add_patch(Rectangle((0, 0), 0.8, 0.8, color="tab:red", alpha=0.14, label="Success area"))
    ax.plot(animal[:, 0], animal[:, 1], linewidth=2.5, label="Animal")
    ax.plot(hunters[:, 0, 0], hunters[:, 0, 1], linewidth=1.7, label="Hunter 1")
    ax.plot(hunters[:, 1, 0], hunters[:, 1, 1], linewidth=1.7, label="Hunter 2")
    ax.scatter(*animal[0], marker="o", s=75, label="Animal start")
    ax.scatter(*animal[-1], marker="*", s=140, color="tab:green", label="Animal end")
    ax.scatter(0, 0, marker="D", s=100, color="tab:red", label="Exit (0,0)")
    ax.scatter(FIXED_HUNTERS[:, 0], FIXED_HUNTERS[:, 1], marker="^", s=65, label="Fixed hunter starts")
    ax.set(xlim=(0, env.map.width_m), ylim=(0, env.map.height_m), xlabel="X (m)", ylabel="Y (m)")
    ax.set_title(
        f"{scenario} fast success: trial={row['trial']}, success={success}, "
        f"total={env.simulation.drive_time_s:.2f}s"
    )
    ax.legend(loc="upper center", ncol=4, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("analysis/exit00_fixed_spawn_1000_comparison"),
    )
    args = parser.parse_args()
    if args.episodes <= 0 or args.workers <= 0:
        parser.error("episodes and workers must be positive")
    root = Path(__file__).resolve().parent
    output_root = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    output_root.mkdir(parents=True, exist_ok=True)
    pgm_path = output_root / "clean_map_exit_00.pgm"
    OccupancyMap.prepare_horizontal_map(
        root / "clean_map.pgm",
        pgm_path,
        width_m=5.6,
        height_m=2.1,
        resolution=0.05,
        exit_center_x_m=0.0,
        exit_width_m=0.8,
        exit_side="bottom",
        simplify_rectangular_room=True,
    )
    normal, normal_time = _run_scenario(
        pgm_path=pgm_path,
        output_dir=output_root / "normal_60s",
        scenario="normal", episodes=args.episodes, seed=args.seed,
        timeout_s=60.0, workers=args.workers,
    )
    corner, corner_time = _run_scenario(
        pgm_path=pgm_path,
        output_dir=output_root / "corner_120s",
        scenario="corner", episodes=args.episodes, seed=args.seed,
        timeout_s=120.0, workers=args.workers,
    )
    overall_rows = [
        {
            "scenario": summary["scenario"],
            "trials": summary["trials"],
            "timeout_s": summary["timeout_s"],
            "successes": summary["successes"],
            "success_rate_percent": summary["success_rate_percent"],
            "timeouts": summary["timeouts"],
            "initial_inside_success_area": summary["initial_inside_success_area"],
            "successful_time_mean_s": summary["successful_time_mean_s"],
            "successful_time_median_s": summary["successful_time_median_s"],
        }
        for summary in (normal, corner)
    ]
    _write_csv(output_root / "overall_comparison.csv", overall_rows)
    _write_csv(output_root / "success_rate_comparison.csv", normal_time + corner_time)
    _plot_success_results(output_root, normal, corner, normal_time, corner_time)

    manifest: list[dict[str, object]] = []
    for scenario, timeout_s in (("normal", 60.0), ("corner", 120.0)):
        results_path = output_root / f"{scenario}_{int(timeout_s)}s" / "results.csv"
        with results_path.open("r", encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        candidates = [
            row for row in rows
            if row["success"] == "True"
            and row["initial_inside_success_area"] != "True"
            and float(row["total_time_s"]) >= 5.0
        ]
        selected = min(candidates, key=lambda row: float(row["total_time_s"]))
        png = output_root / f"{scenario}_fast_success_path.png"
        _plot_fastest_path(
            pgm_path=pgm_path, scenario=scenario, timeout_s=timeout_s,
            row=selected, output=png,
        )
        manifest.append(
            {
                "scenario": scenario,
                "trial": int(selected["trial"]),
                "episode_seed": int(selected["episode_seed"]),
                "total_time_s": float(selected["total_time_s"]),
                "png": str(png),
            }
        )
    _write_csv(output_root / "trajectory_plot_manifest.csv", manifest)
    print("=" * 72)
    for row in overall_rows:
        print(
            f"{row['scenario']}: {row['successes']}/{row['trials']} "
            f"({row['success_rate_percent']:.2f}%), timeouts={row['timeouts']}, "
            f"initial_inside={row['initial_inside_success_area']}"
        )
    print(f"outputs={output_root}")
    print("=" * 72)


if __name__ == "__main__":
    main()
