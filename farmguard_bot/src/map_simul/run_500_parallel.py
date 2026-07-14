from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import csv
import json
import importlib.util
import os
import time
import math

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import cv2
import gymnasium as gym
from gymnasium import spaces
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from herding_control import ControllerConfig, HerdingSupervisor, OccupancyMap
from herding_control.simulation import (
    InitialState,
    SimulationConfig,
    TrialSimulation,
    generate_initial_state,
)
from herding_control.planner import astar_path
from herding_control.types import Point2D, Pose2D
from run_500 import draw_trajectory, summarize


class HerdingEnv(gym.Env):
    metadata = {"render_modes": []}

    CORNER_ENTER_RADIUS_M = 0.70
    CORNER_RELEASE_RADIUS_M = 0.85
    CORNER_TIMEOUT_S = 60.0
    NORMAL_TIMEOUT_S = 20.0
    OPENING_MAX_TIME_S = 4.0
    OPENING_COOLDOWN_S = 1.0
    OPENING_EXIT_PROGRESS_M = 0.05
    SPACING_TOLERANCE_M = 0.10
    SPACING_ACCURACY_REWARD_PER_SECOND = 0.2
    CORNER_NAMES = ("bottom_left", "bottom_right", "top_left", "top_right")

    def __init__(
        self, pgm_path: str, seed: int = 0, scenario: str = "normal",
        record_history: bool = False,
    ) -> None:
        super().__init__()
        self.map = OccupancyMap.from_pgm(pgm_path, resolution=0.05)
        self.supervisor = HerdingSupervisor(
            self.map, ControllerConfig(exit_x_m=2.8, exit_y_m=0.0)
        )
        self.config = SimulationConfig()
        self.base_seed = int(seed)
        if scenario not in ("normal", "corner", "mixed"):
            raise ValueError("scenario must be 'normal', 'corner', or 'mixed'")
        self.scenario = scenario
        self.episode_spawn_scenario = scenario
        self.record_history = record_history
        self.trajectory: list[dict[str, np.ndarray | float]] = []
        self.episode_index = 0
        self.simulation: TrialSimulation | None = None
        self.frames: list[np.ndarray] = []
        self.corner_position: np.ndarray | None = None
        self.opening_hunter_id = 0
        self.opening_direction = np.zeros(2, dtype=float)
        self.opening_steps_remaining = 0
        self.opening_target: np.ndarray | None = None
        self.corner_escape_trigger_count = 0
        self.corner_escape_cooldown_steps = 0
        self.exit_distance_window: list[float] = []
        self.corner_escape_reference_distance = 0.0
        self.corner_escape_success_awarded = False
        self.previous_corner_distance = 0.0
        self.corner_escape_awarded = False
        self.corner_active = False
        self.corner_episode_latched = False
        self.corner_id: int | None = None
        self.corner_detected_time_s: float | None = None
        self.corner_release_time_s: float | None = None
        self.corner_escape_complete = False
        self.opening_start_exit_distance = 0.0
        self.opening_started_time_s: float | None = None
        self.opening_total_steps = 0
        self.opening_waypoints: list[np.ndarray] = []
        self.opening_waypoint_index = 0
        self.opening_imitation_error_sum = 0.0
        self.opening_imitation_error_count = 0
        self.corner_terminal_time_reward = 0.0
        self.safety_projection_count = 0
        self.spacing_accuracy_reward_sum = 0.0
        self.spacing_within_tolerance_steps = 0
        self.spacing_reward_steps = 0
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(
            0, 255, shape=(28, self.map.height_px, self.map.width_px), dtype=np.uint8
        )
        self.exit_layer = np.zeros((self.map.height_px, self.map.width_px), dtype=np.uint8)
        for row in range(self.map.height_px):
            for col in range(self.map.width_px):
                point = self.map.grid_to_world(row, col)
                if 2.4 <= point.x <= 3.2 and 0.0 <= point.y <= 0.8:
                    self.exit_layer[row, col] = 255

    def _blob(self, point: np.ndarray, sigma_px: float = 2.0) -> np.ndarray:
        row, col = self.map.world_to_grid(Point2D(float(point[0]), float(point[1])))
        yy, xx = np.ogrid[: self.map.height_px, : self.map.width_px]
        squared = (yy - row) ** 2 + (xx - col) ** 2
        return np.clip(255.0 * np.exp(-squared / (2.0 * sigma_px**2)), 0, 255).astype(np.uint8)

    def _frame(self, measured_animal: np.ndarray) -> np.ndarray:
        if self.simulation is None:
            raise RuntimeError("Environment must be reset before observation")
        occupancy = np.where(self.map.free_mask, 0, 255).astype(np.uint8)
        corner_state = np.zeros_like(occupancy)
        if self.corner_active:
            corner_state.fill(255)
        elif self.corner_episode_latched:
            corner_state.fill(128)
        opening_target = (
            self._blob(self.opening_target)
            if self.opening_target is not None and self.opening_steps_remaining > 0
            else np.zeros_like(occupancy)
        )
        return np.stack(
            [
                occupancy,
                self.exit_layer,
                self._blob(measured_animal),
                self._blob(self.simulation.hunter_positions[0]),
                self._blob(self.simulation.hunter_positions[1]),
                corner_state,
                opening_target,
            ]
        )

    def _observation(self, measured_animal: np.ndarray) -> np.ndarray:
        self.frames.append(self._frame(measured_animal))
        self.frames = self.frames[-4:]
        while len(self.frames) < 4:
            self.frames.insert(0, self.frames[0].copy())
        return np.concatenate(self.frames, axis=0)

    def _corner_initial_state(
        self, rng: np.random.Generator, corner_index: int | None = None
    ) -> InitialState:
        corner_index = (
            int(rng.integers(0, 4)) if corner_index is None else int(corner_index)
        )
        if not 0 <= corner_index < 4:
            raise ValueError("corner_index must be in [0, 3]")
        left = corner_index in (0, 2)
        bottom = corner_index in (0, 1)
        corner = np.array(
            [0.0 if left else self.map.width_m, 0.0 if bottom else self.map.height_m]
        )
        inward_x = 1.0 if left else -1.0
        inward_y = 1.0 if bottom else -1.0
        animal = np.array(
            [
                rng.uniform(0.20, 0.45) if left else self.map.width_m - rng.uniform(0.20, 0.45),
                rng.uniform(0.20, 0.45) if bottom else self.map.height_m - rng.uniform(0.20, 0.45),
            ],
            dtype=float,
        )
        # Start the corner curriculum at the required rigid 1.2 m separation.
        diagonal_leg = self.config.hunter_spacing_m / math.sqrt(2.0)
        base_offset = 0.10
        outer_offset = base_offset + diagonal_leg
        hunters = np.array(
            [
                animal + np.array([outer_offset * inward_x, base_offset * inward_y]),
                animal + np.array([base_offset * inward_x, outer_offset * inward_y]),
            ],
            dtype=float,
        )
        self.corner_position = corner
        self.opening_hunter_id = 0
        self.opening_direction = np.array([inward_x, 0.0], dtype=float)
        self.opening_steps_remaining = 0
        self.opening_target = None
        self.previous_corner_distance = float(np.linalg.norm(animal - corner))
        self.corner_escape_awarded = False
        return InitialState(animal_position=animal, hunter_positions=hunters)

    def _corner_points(self) -> np.ndarray:
        return np.array(
            [
                [0.0, 0.0],
                [self.map.width_m, 0.0],
                [0.0, self.map.height_m],
                [self.map.width_m, self.map.height_m],
            ],
            dtype=float,
        )

    def _update_corner_state(self, filtered_animal: np.ndarray) -> None:
        """Update the 70/85 cm hysteresis using only the filtered measurement."""
        if self.simulation is None:
            return
        animal = np.asarray(filtered_animal, dtype=float)
        corners = self._corner_points()
        distances = np.linalg.norm(corners - animal[None, :], axis=1)

        if self.corner_active and self.corner_id is not None:
            active_distance = float(distances[self.corner_id])
            if active_distance >= self.CORNER_RELEASE_RADIUS_M - 1e-9:
                self.corner_active = False
                if self.corner_release_time_s is None:
                    self.corner_release_time_s = self.simulation.drive_time_s
        else:
            nearest = int(np.argmin(distances))
            if float(distances[nearest]) <= self.CORNER_ENTER_RADIUS_M + 1e-9:
                self.corner_active = True
                self.corner_id = nearest
                self.corner_position = corners[nearest].copy()
                self.previous_corner_distance = float(distances[nearest])
                if not self.corner_episode_latched:
                    self.corner_episode_latched = True
                    self.corner_detected_time_s = self.simulation.drive_time_s
                    self.config.max_drive_time_s = self.CORNER_TIMEOUT_S
                    self.simulation.config.max_drive_time_s = self.CORNER_TIMEOUT_S

    def _animal_exit_route_direction(self, animal: np.ndarray) -> np.ndarray:
        """Return the first traversable A* direction from the animal to the exit."""
        start = Point2D(float(animal[0]), float(animal[1]))
        goal = Point2D(2.8, 0.4)
        try:
            path = astar_path(
                self.map,
                start,
                goal,
                inflation_radius_m=max(0.0, self.config.animal_radius_m),
            )
        except RuntimeError:
            path = []
        for waypoint in path:
            delta = np.array([waypoint.x - animal[0], waypoint.y - animal[1]])
            norm = float(np.linalg.norm(delta))
            if norm >= 0.08:
                return delta / norm
        direct = np.array([goal.x - animal[0], goal.y - animal[1]], dtype=float)
        norm = float(np.linalg.norm(direct))
        return direct / norm if norm > 1e-9 else np.array([0.0, -1.0])

    def _start_corner_escape(self) -> None:
        """Move the hunter blocking the animal-to-exit corridor sideways."""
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
        distance = float(np.linalg.norm(np.array([2.8, 0.4]) - animal))
        relative = hunters - animal
        # The hunter most nearly in front of the first A* segment is blocking the route.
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

        def target_score(target: np.ndarray) -> float:
            point = Point2D(float(target[0]), float(target[1]))
            if not self.map.is_free(point, radius_m=self.config.hunter_radius_m):
                return -1e6
            if float(np.linalg.norm(target - animal)) < 0.35:
                return -1e6
            target_relative = target - animal
            corridor_offset = abs(float(
                target_relative[0] * direction[1]
                - target_relative[1] * direction[0]
            ))
            blocks_forward = max(0.0, float(np.dot(target_relative, direction)))
            movement = float(np.linalg.norm(target - current))
            return 3.0 * corridor_offset - blocks_forward - 0.15 * movement

        best_target = max(candidates, key=target_score)
        if target_score(best_target) <= -1e5:
            perpendicular = np.array([-direction[1], direction[0]], dtype=float)
            fallback = other + self.config.hunter_spacing_m * perpendicular
            free = self.map.nearest_free(
                Point2D(float(fallback[0]), float(fallback[1])),
                radius_m=self.config.hunter_radius_m,
            )
            best_target = np.array([free.x, free.y], dtype=float)
        self.opening_target = best_target
        self.opening_direction = self.opening_target - current
        try:
            path = astar_path(
                self.map,
                Point2D(float(current[0]), float(current[1])),
                Point2D(float(best_target[0]), float(best_target[1])),
                inflation_radius_m=self.config.hunter_radius_m,
            )
        except RuntimeError:
            path = []
        self.opening_waypoints = [
            np.array([point.x, point.y], dtype=float)
            for point in path
            if float(np.linalg.norm(np.array([point.x, point.y]) - current)) >= 0.05
        ] or [best_target.copy()]
        self.opening_waypoint_index = 0
        self.opening_steps_remaining = int(round(self.OPENING_MAX_TIME_S / self.config.dt))
        self.opening_started_time_s = self.simulation.drive_time_s
        if self.corner_escape_trigger_count == 0:
            self.corner_escape_reference_distance = distance
        self.opening_start_exit_distance = distance
        self.corner_escape_trigger_count += 1

    def _corner_escape_action(self) -> np.ndarray:
        action = np.zeros(4, dtype=float)
        if self.simulation is None or not self.opening_waypoints:
            return action
        hunter_id = self.opening_hunter_id
        position = self.simulation.hunter_positions[hunter_id]
        while self.opening_waypoint_index < len(self.opening_waypoints) - 1:
            waypoint = self.opening_waypoints[self.opening_waypoint_index]
            if float(np.linalg.norm(waypoint - position)) >= 0.08:
                break
            self.opening_waypoint_index += 1
        waypoint = self.opening_waypoints[self.opening_waypoint_index]
        delta = waypoint - position
        distance = float(np.linalg.norm(delta))
        if distance < 0.08:
            return action
        desired_yaw = math.atan2(delta[1], delta[0])
        yaw_error = math.atan2(
            math.sin(desired_yaw - self.simulation.hunter_yaws[hunter_id]),
            math.cos(desired_yaw - self.simulation.hunter_yaws[hunter_id]),
        )
        offset = 2 * hunter_id
        action[offset] = self.config.hunter_speed_mps * max(0.0, math.cos(yaw_error))
        action[offset + 1] = float(np.clip(
            3.0 * yaw_error,
            -self.config.hunter_angular_speed_radps,
            self.config.hunter_angular_speed_radps,
        ))
        return action

    def _physical_to_normalized_action(self, action: np.ndarray) -> np.ndarray:
        command = np.asarray(action, dtype=float)
        return np.clip(
            np.array(
                [
                    2.0 * command[0] / self.config.hunter_speed_mps - 1.0,
                    command[1] / self.config.hunter_angular_speed_radps,
                    2.0 * command[2] / self.config.hunter_speed_mps - 1.0,
                    command[3] / self.config.hunter_angular_speed_radps,
                ],
                dtype=float,
            ),
            -1.0,
            1.0,
        )

    def _project_physical_action(self, action: np.ndarray) -> np.ndarray:
        """Remove commands that would attempt a wall or hunter collision."""
        if self.simulation is None:
            return np.asarray(action, dtype=float)
        command = np.asarray(action, dtype=float).copy()
        linear = np.clip(command[[0, 2]], 0.0, self.config.hunter_speed_mps)
        angular = np.clip(
            command[[1, 3]],
            -self.config.hunter_angular_speed_radps,
            self.config.hunter_angular_speed_radps,
        )
        proposed_yaws = self.simulation.hunter_yaws + angular * self.config.dt
        directions = np.column_stack((np.cos(proposed_yaws), np.sin(proposed_yaws)))
        proposed = self.simulation.hunter_positions + directions * linear[:, None] * self.config.dt
        valid = np.ones(2, dtype=bool)
        for hunter_id, position in enumerate(proposed):
            if not self.map.is_free(
                Point2D(float(position[0]), float(position[1])),
                radius_m=self.config.hunter_radius_m,
            ):
                valid[hunter_id] = False
        candidate = np.where(valid[:, None], proposed, self.simulation.hunter_positions)
        if float(np.linalg.norm(candidate[1] - candidate[0])) < 2.0 * self.config.hunter_radius_m:
            valid[:] = False
        for hunter_id, allowed in enumerate(valid):
            if not allowed and command[2 * hunter_id] > 0.0:
                command[2 * hunter_id] = 0.0
                self.safety_projection_count += 1
        return command

    def _finish_corner_opening(self, escaped: bool) -> None:
        self.opening_steps_remaining = 0
        self.corner_escape_cooldown_steps = int(
            round(self.OPENING_COOLDOWN_S / self.config.dt)
        )
        if escaped:
            self.corner_escape_complete = True
            self.corner_escape_awarded = True
            self.corner_escape_success_awarded = True

    def _formation_reward(self) -> float:
        if self.simulation is None:
            return 0.0
        animal = self.simulation.animal_position
        exit_xy = np.array([2.8, 0.0])
        away_from_exit = animal - exit_xy
        norm = float(np.linalg.norm(away_from_exit))
        if norm < 1e-9:
            return 0.2
        desired_center = animal + 0.35 * away_from_exit / norm
        hunters = self.simulation.hunter_positions
        center_score = math.exp(-2.0 * float(np.linalg.norm(np.mean(hunters, axis=0) - desired_center)))
        line = hunters[1] - hunters[0]
        line_norm = float(np.linalg.norm(line))
        alignment = 0.0 if line_norm < 1e-9 else abs(float(np.dot(line / line_norm, away_from_exit / norm)))
        return 0.2 * center_score * (1.0 - alignment)

    def _spacing_accuracy_reward(self, spacing_error_m: float) -> float:
        quality = max(
            0.0,
            1.0 - float(spacing_error_m) / self.SPACING_TOLERANCE_M,
        )
        return self.SPACING_ACCURACY_REWARD_PER_SECOND * self.config.dt * quality

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[np.ndarray, dict[str, object]]:
        super().reset(seed=seed)
        episode_seed = self.base_seed + self.episode_index if seed is None else int(seed)
        self.episode_index += 1
        rng = np.random.default_rng(episode_seed)
        self.config.max_drive_time_s = self.NORMAL_TIMEOUT_S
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
        self.episode_spawn_scenario = (
            "corner" if self.scenario == "mixed" and rng.random() < 0.5
            else "normal" if self.scenario == "mixed"
            else self.scenario
        )
        forced_corner_id = (
            int(options["corner_id"])
            if options is not None and "corner_id" in options
            else None
        )
        if self.episode_spawn_scenario == "corner":
            initial_state = self._corner_initial_state(rng, forced_corner_id)
        else:
            initial_state = generate_initial_state(
                self.map,
                self.supervisor,
                np.array([2.8, 1.0]),
                rng,
                self.config,
            )
        simulation_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        self.simulation = TrialSimulation(
            self.map,
            self.supervisor,
            initial_state,
            simulation_seed,
            self.config,
            save_history=False,
        )
        if self.episode_spawn_scenario == "corner":
            self.simulation.hunter_yaws[0] = math.atan2(
                self.opening_direction[1], self.opening_direction[0]
            )
            delta = initial_state.animal_position - initial_state.hunter_positions[1]
            self.simulation.hunter_yaws[1] = math.atan2(delta[1], delta[0])
        measured = self.simulation.reset_rl()
        self.exit_distance_window = [float(np.linalg.norm(
            self.simulation.animal_position - np.array([2.8, 0.4])
        ))]
        self._update_corner_state(self.simulation.filtered_animal)
        if self.corner_active:
            self._start_corner_escape()
        self.trajectory = []
        self._record_trajectory()
        self.frames = []
        observation = self._observation(measured)
        return observation, {
            "episode_seed": episode_seed,
            "requested_scenario": self.scenario,
            "spawn_scenario": self.episode_spawn_scenario,
            "initial_animal": initial_state.animal_position.copy(),
            "hunter_spawns": initial_state.hunter_positions.copy(),
            "corner_episode_latched": self.corner_episode_latched,
        }

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        if self.simulation is None:
            raise RuntimeError("Environment must be reset before step")
        normalized = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        physical_action = np.array(
            [
                (normalized[0] + 1.0) * 0.5 * self.config.hunter_speed_mps,
                normalized[1] * self.config.hunter_angular_speed_radps,
                (normalized[2] + 1.0) * 0.5 * self.config.hunter_speed_mps,
                normalized[3] * self.config.hunter_angular_speed_radps,
            ]
        )
        current_exit_distance = float(np.linalg.norm(
            self.simulation.animal_position - np.array([2.8, 0.4])
        ))
        self.exit_distance_window.append(current_exit_distance)
        self.exit_distance_window = self.exit_distance_window[-30:]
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
        curriculum_active = self.opening_steps_remaining > 0
        exception_action = None
        if curriculum_active:
            exception_action = self._corner_escape_action()
            physical_action = exception_action
        physical_action = self._project_physical_action(physical_action)
        if exception_action is not None:
            exception_action = physical_action.copy()
        teaching_action = self._physical_to_normalized_action(physical_action)
        result = self.simulation.step_rl(physical_action)
        self._record_trajectory()
        success = bool(result["success"])
        self._update_corner_state(self.simulation.filtered_animal)
        exit_distance = float(np.linalg.norm(
            self.simulation.animal_position - np.array([2.8, 0.4])
        ))
        filtered_exit_distance = float(np.linalg.norm(
            self.simulation.filtered_animal - np.array([2.8, 0.4])
        ))
        if curriculum_active:
            self.opening_total_steps += 1
            self.opening_steps_remaining -= 1
            escaped = bool(
                not self.corner_active
                and self.corner_escape_reference_distance - filtered_exit_distance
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
            and self.corner_escape_reference_distance - filtered_exit_distance
            >= self.OPENING_EXIT_PROGRESS_M
        ):
            self._finish_corner_opening(escaped=True)

        timeout_limit_s = (
            self.CORNER_TIMEOUT_S if self.corner_episode_latched
            else self.NORMAL_TIMEOUT_S
        )
        # Success is deliberately checked first at the exact deadline.
        timeout = bool(not success and self.simulation.drive_time_s >= timeout_limit_s)
        result["timeout"] = timeout
        reward = 5.0 * float(result["distance_progress_m"]) - 0.01
        reward -= 2.0 * (
            int(result["hunter_wall_collision_attempts"])
            + int(result["hunter_collision_attempts"])
        )
        reward -= 0.2 * int(bool(result["animal_wall_blocked"]))
        reward += self._formation_reward()
        spacing_error = abs(
            float(result["spacing_m"]) - self.config.hunter_spacing_m
        )
        spacing_accuracy_reward = self._spacing_accuracy_reward(spacing_error)
        self.spacing_accuracy_reward_sum += spacing_accuracy_reward
        self.spacing_within_tolerance_steps += int(
            spacing_error <= self.SPACING_TOLERANCE_M
        )
        self.spacing_reward_steps += 1
        reward -= 0.1 * spacing_error
        reward += spacing_accuracy_reward
        if exception_action is not None:
            # Although the safe exception is executed, reward the sampled policy action
            # for matching it so PPO can absorb the successful opening behaviour.
            exception_normalized = self._physical_to_normalized_action(exception_action)
            imitation_error = float(np.mean((normalized - exception_normalized) ** 2))
            reward += 0.5 * math.exp(-2.0 * imitation_error)
            self.opening_imitation_error_sum += imitation_error
            self.opening_imitation_error_count += 1
        if self.corner_episode_latched and self.corner_position is not None:
            corner_distance = float(
                np.linalg.norm(self.simulation.animal_position - self.corner_position)
            )
            reward += 2.0 * (corner_distance - self.previous_corner_distance)
            self.previous_corner_distance = corner_distance
        if success:
            if self.corner_episode_latched:
                self.corner_terminal_time_reward = 100.0 * max(
                    0.0, 1.0 - self.simulation.drive_time_s / self.CORNER_TIMEOUT_S
                )
                reward += self.corner_terminal_time_reward
            else:
                reward += 100.0
                reward += 2.0 * max(
                    0.0, self.NORMAL_TIMEOUT_S - self.simulation.drive_time_s
                )
        elif timeout:
            # A corner timeout has zero terminal reward; dense shaping is retained.
            if not self.corner_episode_latched:
                reward -= 20.0
        observation = self._observation(np.asarray(result["measured_animal"]))
        info = dict(result)
        info["scenario"] = self.scenario
        info["spawn_scenario"] = self.episode_spawn_scenario
        info["corner_active"] = self.corner_active
        info["corner_episode_latched"] = self.corner_episode_latched
        info["corner_id"] = (
            self.CORNER_NAMES[self.corner_id] if self.corner_id is not None else None
        )
        info["corner_timeout_limit_s"] = timeout_limit_s
        info["curriculum_opening_active"] = curriculum_active
        info["corner_escape_hunter_id"] = self.opening_hunter_id if curriculum_active else None
        info["corner_escape_trigger_count"] = self.corner_escape_trigger_count
        info["corner_escape_success"] = self.corner_escape_complete
        info["corner_terminal_time_reward"] = self.corner_terminal_time_reward
        info["exception_override"] = exception_action is not None
        info["policy_action_normalized"] = normalized.astype(np.float32)
        info["teaching_action_normalized"] = teaching_action.astype(np.float32)
        info["safety_projection_count"] = self.safety_projection_count
        info["spacing_error_m"] = spacing_error
        info["spacing_tolerance_m"] = self.SPACING_TOLERANCE_M
        info["spacing_within_tolerance"] = bool(
            spacing_error <= self.SPACING_TOLERANCE_M
        )
        info["spacing_accuracy_reward"] = spacing_accuracy_reward
        if success or timeout:
            info["episode_metrics"] = self.episode_metrics(success, timeout)
        return observation, float(reward), success, timeout, info

    def _record_trajectory(self) -> None:
        if not self.record_history or self.simulation is None:
            return
        self.trajectory.append(
            {
                "time_s": self.simulation.drive_time_s,
                "animal": self.simulation.animal_position.copy(),
                "hunters": self.simulation.hunter_positions.copy(),
            }
        )

    def episode_metrics(self, success: bool, timeout: bool) -> dict[str, object]:
        if self.simulation is None:
            raise RuntimeError("No active simulation")
        sim = self.simulation
        initial_distance = float(np.linalg.norm(sim.initial_state.animal_position - np.array([2.8, 0.0])))
        final_distance = float(np.linalg.norm(sim.animal_position - np.array([2.8, 0.0])))
        duration = max(sim.drive_time_s, sim.config.dt)
        return {
            "scenario": self.scenario,
            "spawn_scenario": self.episode_spawn_scenario,
            "success": success,
            "timeout": timeout,
            "total_time_s": sim.drive_time_s,
            "animal_exit_progress_speed_mps": max(0.0, initial_distance - final_distance) / duration,
            "wall_blocked_frames": sim.wall_blocked_frames,
            "hunter_collision_attempts": sim.hunter_collision_attempts,
            "hunter_wall_collision_attempts": sim.hunter_wall_collision_attempts,
            "mean_spacing_error_m": sim.spacing_error_sum_m / max(1, sim.rl_step_count),
            "maximum_spacing_error_m": sim.maximum_spacing_error_m,
            "spacing_tolerance_m": self.SPACING_TOLERANCE_M,
            "spacing_within_tolerance_rate_percent": 100.0
            * self.spacing_within_tolerance_steps
            / max(1, self.spacing_reward_steps),
            "spacing_accuracy_reward_mean": self.spacing_accuracy_reward_sum
            / max(1, self.spacing_reward_steps),
            "corner_episode_latched": self.corner_episode_latched,
            "corner_active_at_end": self.corner_active,
            "corner_id": (
                self.CORNER_NAMES[self.corner_id] if self.corner_id is not None else None
            ),
            "corner_detected_time_s": self.corner_detected_time_s,
            "corner_release_time_s": self.corner_release_time_s,
            "corner_timeout_limit_s": (
                self.CORNER_TIMEOUT_S if self.corner_episode_latched
                else self.NORMAL_TIMEOUT_S
            ),
            "corner_escaped": self.corner_escape_complete if self.corner_episode_latched else None,
            "corner_escape_trigger_count": self.corner_escape_trigger_count,
            "corner_escape_retry_count": max(0, self.corner_escape_trigger_count - 1),
            "corner_escape_success": (
                self.corner_escape_complete if self.corner_episode_latched else None
            ),
            "corner_opening_hunter_id": (
                self.opening_hunter_id if self.corner_escape_trigger_count > 0 else None
            ),
            "corner_opening_duration_s": self.opening_total_steps * self.config.dt,
            "corner_opening_imitation_error_mean": (
                self.opening_imitation_error_sum / self.opening_imitation_error_count
                if self.opening_imitation_error_count else None
            ),
            "corner_terminal_time_reward": self.corner_terminal_time_reward,
            "safety_projection_count": self.safety_projection_count,
            "initial_animal_x": float(sim.initial_state.animal_position[0]),
            "initial_animal_y": float(sim.initial_state.animal_position[1]),
        }


class HerdingCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box, features_dim: int = 256) -> None:
        super().__init__(observation_space, features_dim)
        channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            sample = torch.as_tensor(observation_space.sample()[None]).float()
            flattened = self.cnn(sample).shape[1]
        self.linear = nn.Sequential(nn.Linear(flattened, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations.float() / 255.0))


class HerdingTransformer(BaseFeaturesExtractor):
    """Pure patch Transformer: no convolutional layers are used."""

    def __init__(
        self,
        observation_space: spaces.Box,
        features_dim: int = 256,
        patch_size: int = 7,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_dim: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(observation_space, features_dim)
        channels, height, width = observation_space.shape
        if height % patch_size or width % patch_size:
            raise ValueError("Observation dimensions must be divisible by patch_size")
        self.patch_size = patch_size
        self.unfold = nn.Unfold(kernel_size=patch_size, stride=patch_size)
        patch_dim = channels * patch_size * patch_size
        patch_count = (height // patch_size) * (width // patch_size)
        self.patch_embedding = nn.Linear(patch_dim, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.position_embedding = nn.Parameter(
            torch.zeros(1, patch_count + 1, embed_dim)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=depth,
            norm=nn.LayerNorm(embed_dim),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, features_dim),
            nn.GELU(),
        )
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        images = observations.float() / 255.0
        patches = self.unfold(images).transpose(1, 2)
        tokens = self.patch_embedding(patches)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat((cls, tokens), dim=1) + self.position_embedding
        encoded = self.encoder(tokens)
        return self.output(encoded[:, 0])


def save_case_plot(
    trajectory: list[dict[str, np.ndarray | float]], metrics: dict[str, object],
    output: Path, title: str,
) -> None:
    animal = np.vstack([np.asarray(item["animal"]) for item in trajectory])
    hunters = np.stack([np.asarray(item["hunters"]) for item in trajectory])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.imshow(
        np.flipud(OccupancyMap.from_pgm(Path(__file__).with_name("clean_map_horizontal_center_exit.pgm"), 0.05).image),
        cmap="gray", extent=(0, 5.6, 0, 2.1), origin="lower", alpha=0.35,
    )
    ax.add_patch(Rectangle((2.4, 0.0), 0.8, 0.8, color="red", alpha=0.18, label="Success square"))
    ax.plot(animal[:, 0], animal[:, 1], label="Animal", linewidth=2.2)
    ax.plot(hunters[:, 0, 0], hunters[:, 0, 1], label="Hunter 1", linewidth=1.6)
    ax.plot(hunters[:, 1, 0], hunters[:, 1, 1], label="Hunter 2", linewidth=1.6)
    ax.scatter(*animal[0], marker="o", s=70, color="tab:blue")
    ax.scatter(*animal[-1], marker="*", s=130, color="tab:green")
    ax.set(xlim=(0, 5.6), ylim=(0, 2.1), xlabel="X (m)", ylabel="Y (m)", title=title)
    ax.legend(loc="upper center", ncol=4)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def evaluate_policy(
    model: PPO, pgm_path: Path, episodes: int, seed: int, scenario: str = "normal",
    case_output_dir: Path | None = None,
) -> dict[str, object]:
    env = HerdingEnv(
        str(pgm_path), seed=seed, scenario=scenario,
        record_history=case_output_dir is not None,
    )
    rows: list[dict[str, object]] = []
    cases: list[tuple[dict[str, object], list[dict[str, np.ndarray | float]]]] = []
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        terminated = truncated = False
        info: dict[str, object] = {}
        while not (terminated or truncated):
            action, _ = model.predict(observation, deterministic=True)
            observation, _, terminated, truncated, info = env.step(action)
        row = dict(info["episode_metrics"])
        row["episode"] = episode
        row["episode_seed"] = seed + episode
        rows.append(row)
        if case_output_dir is not None:
            cases.append((row, list(env.trajectory)))
    env.close()
    successes = sum(bool(row["success"]) for row in rows)
    recent_rows = rows[-10:]
    recent_successes = sum(bool(row["success"]) for row in recent_rows)
    corner_rows = [row for row in rows if bool(row["corner_episode_latched"])]
    per_corner: dict[str, dict[str, float | int]] = {}
    for corner_name in HerdingEnv.CORNER_NAMES:
        selected = [row for row in corner_rows if row["corner_id"] == corner_name]
        corner_successes = sum(bool(row["success"]) for row in selected)
        per_corner[corner_name] = {
            "episodes": len(selected),
            "successes": corner_successes,
            "success_rate_percent": 100.0 * corner_successes / max(1, len(selected)),
        }
    times = np.array([float(row["total_time_s"]) for row in rows], dtype=float)
    spacing = np.array([float(row["mean_spacing_error_m"]) for row in rows], dtype=float)
    spacing_maximum = np.array(
        [float(row["maximum_spacing_error_m"]) for row in rows], dtype=float
    )
    spacing_tolerance_rates = np.array(
        [float(row["spacing_within_tolerance_rate_percent"]) for row in rows],
        dtype=float,
    )
    spacing_accuracy_rewards = np.array(
        [float(row["spacing_accuracy_reward_mean"]) for row in rows], dtype=float
    )
    selected_cases: dict[str, list[dict[str, object]]] = {"best": [], "worst": []}
    if case_output_dir is not None:
        case_output_dir.mkdir(parents=True, exist_ok=True)
        successes_cases = [case for case in cases if bool(case[0]["success"])]
        successes_cases.sort(key=lambda case: (
            float(case[0]["total_time_s"]),
            int(case[0]["hunter_wall_collision_attempts"]) + int(case[0]["hunter_collision_attempts"]),
            float(case[0]["mean_spacing_error_m"]),
        ))
        worst_cases = sorted(cases, key=lambda case: (
            bool(case[0]["success"]),
            float(case[0]["animal_exit_progress_speed_mps"]),
            -float(case[0]["total_time_s"]),
            -int(case[0]["wall_blocked_frames"]),
            -int(case[0]["hunter_wall_collision_attempts"]),
        ))
        for label, chosen in (("best", successes_cases[:5]), ("worst", worst_cases[:5])):
            for rank, (row, trajectory) in enumerate(chosen, 1):
                path = case_output_dir / f"{label}_{rank}_episode_{row['episode']}.png"
                save_case_plot(trajectory, row, path, f"{scenario} {label} #{rank}: success={row['success']}, time={row['total_time_s']:.2f}s")
                entry = dict(row)
                entry["trajectory_png"] = str(path)
                selected_cases[label].append(entry)
        (case_output_dir / "selected_cases.json").write_text(
            json.dumps(selected_cases, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    return {
        "scenario": scenario,
        "episodes": episodes,
        "successes": successes,
        "success_rate_percent": 100.0 * successes / max(1, episodes),
        "recent_10_episodes": len(recent_rows),
        "recent_10_successes": recent_successes,
        "recent_10_success_rate_percent": (
            100.0 * recent_successes / max(1, len(recent_rows))
        ),
        "total_time_mean_s": float(times.mean()),
        "total_time_rms_s": float(np.sqrt(np.mean(times * times))),
        "exit_progress_speed_mean_mps": float(np.mean([row["animal_exit_progress_speed_mps"] for row in rows])),
        "animal_wall_blocked_frames": int(sum(int(row["wall_blocked_frames"]) for row in rows)),
        "hunter_collision_attempts": int(sum(int(row["hunter_collision_attempts"]) for row in rows)),
        "hunter_wall_collision_attempts": int(sum(int(row["hunter_wall_collision_attempts"]) for row in rows)),
        "mean_spacing_error_m": float(spacing.mean()),
        "maximum_spacing_error_m": float(spacing_maximum.max()),
        "spacing_tolerance_m": HerdingEnv.SPACING_TOLERANCE_M,
        "spacing_within_tolerance_rate_percent": float(
            spacing_tolerance_rates.mean()
        ),
        "spacing_accuracy_reward_mean": float(spacing_accuracy_rewards.mean()),
        "corner_episode_count": len(corner_rows),
        "corner_escape_rate_percent": (
            100.0 * sum(bool(row["corner_escaped"]) for row in corner_rows)
            / max(1, len(corner_rows))
            if corner_rows else None
        ),
        "per_corner": per_corner,
        "episodes_detail": rows,
        "selected_cases": selected_cases,
    }


class SuccessEvalCallback(BaseCallback):
    def __init__(
        self, pgm_path: Path, model_path: Path, eval_freq: int = 50_000,
        episodes: int = 100, seed: int = 20260711,
        log_dir: Path | None = None,
        scenario: str = "normal",
    ) -> None:
        super().__init__()
        self.pgm_path = pgm_path
        self.model_path = model_path
        self.eval_freq = eval_freq
        self.episodes = episodes
        self.seed = seed
        self.log_dir = log_dir
        self.scenario = scenario
        self.best_success_rate = -1.0
        self.best_selection_score = (-math.inf, -math.inf, -math.inf, -math.inf)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq != 0:
            return True
        case_dir = (
            self.log_dir / f"cases_step_{self.num_timesteps}"
            if self.log_dir is not None and self.num_timesteps >= 200_000
            else None
        )
        if self.scenario == "mixed":
            normal_metrics = evaluate_policy(
                self.model,
                self.pgm_path,
                self.episodes,
                self.seed,
                "normal",
                case_output_dir=case_dir / "normal" if case_dir is not None else None,
            )
            corner_metrics = evaluate_policy(
                self.model,
                self.pgm_path,
                self.episodes,
                self.seed + 100_000,
                "corner",
                case_output_dir=case_dir / "corner" if case_dir is not None else None,
            )
            metrics = {
                "scenario": "mixed",
                "normal": normal_metrics,
                "corner": corner_metrics,
                # Model selection must meet both tasks, not hide the weaker one.
                "success_rate_percent": min(
                    float(normal_metrics["success_rate_percent"]),
                    float(corner_metrics["success_rate_percent"]),
                ),
            }
        else:
            metrics = evaluate_policy(
                self.model, self.pgm_path, self.episodes, self.seed, self.scenario,
                case_output_dir=case_dir,
            )
        metrics["timesteps"] = self.num_timesteps
        metrics["validation_seed_start"] = self.seed
        success_rate = float(metrics["success_rate_percent"])
        if self.scenario == "mixed":
            success_sum = float(metrics["normal"]["success_rate_percent"]) + float(
                metrics["corner"]["success_rate_percent"]
            )
            spacing_tolerance_rate = min(
                float(
                    metrics["normal"]["spacing_within_tolerance_rate_percent"]
                ),
                float(
                    metrics["corner"]["spacing_within_tolerance_rate_percent"]
                ),
            )
            spacing_error = max(
                float(metrics["normal"]["mean_spacing_error_m"]),
                float(metrics["corner"]["mean_spacing_error_m"]),
            )
        else:
            success_sum = success_rate
            spacing_tolerance_rate = float(
                metrics["spacing_within_tolerance_rate_percent"]
            )
            spacing_error = float(metrics["mean_spacing_error_m"])
        selection_score = (
            success_rate,
            success_sum,
            spacing_tolerance_rate,
            -spacing_error,
        )
        if self.scenario == "mixed":
            print(
                f"Validation at {self.num_timesteps}: "
                f"normal={metrics['normal']['success_rate_percent']:.2f}%, "
                f"corner={metrics['corner']['success_rate_percent']:.2f}%, "
                f"selection_min={success_rate:.2f}%"
            )
        else:
            print(f"Validation at {self.num_timesteps}: success={success_rate:.2f}%")
        if self.log_dir is not None:
            with (self.log_dir / "validation_history.jsonl").open(
                "a", encoding="utf-8"
            ) as file:
                file.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        if selection_score > self.best_selection_score:
            self.best_selection_score = selection_score
            self.best_success_rate = success_rate
            self.model.save(str(self.model_path))
            self.model_path.with_suffix(".validation.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return True


def _make_env(pgm_path: Path, seed: int, scenario: str):
    def factory() -> HerdingEnv:
        return HerdingEnv(str(pgm_path), seed=seed, scenario=scenario)
    return factory


def _expert_transformer_action(env: HerdingEnv) -> np.ndarray:
    """Convert the existing rule-based pair order into Transformer action labels."""
    if env.simulation is None:
        raise RuntimeError("Environment must be reset before requesting expert action")
    sim = env.simulation
    poses = tuple(
        Pose2D(
            float(sim.hunter_positions[index, 0]),
            float(sim.hunter_positions[index, 1]),
            float(sim.hunter_yaws[index]),
        )
        for index in range(2)
    )
    animal = Point2D(float(sim.filtered_animal[0]), float(sim.filtered_animal[1]))
    pair_order = env.supervisor.plan_pair_orders(
        poses, animal, phase="active", plan_paths=False
    )
    physical = np.zeros(4, dtype=float)
    for hunter_id, order in enumerate(pair_order.orders):
        position = sim.hunter_positions[hunter_id]
        delta = np.array(
            [order.target_pose.x - position[0], order.target_pose.y - position[1]],
            dtype=float,
        )
        distance = float(np.linalg.norm(delta))
        if distance < 0.03:
            continue
        desired_yaw = math.atan2(float(delta[1]), float(delta[0]))
        yaw_error = math.atan2(
            math.sin(desired_yaw - sim.hunter_yaws[hunter_id]),
            math.cos(desired_yaw - sim.hunter_yaws[hunter_id]),
        )
        offset = 2 * hunter_id
        physical[offset] = min(
            env.config.hunter_speed_mps,
            distance / env.config.dt,
        ) * max(0.0, math.cos(yaw_error))
        physical[offset + 1] = float(np.clip(
            3.0 * yaw_error,
            -env.config.hunter_angular_speed_radps,
            env.config.hunter_angular_speed_radps,
        ))
    return env._physical_to_normalized_action(physical).astype(np.float32)


def run_transformer_corner_preflight(
    pgm_path: Path,
    output_dir: Path,
    base_seed: int,
    episodes_per_corner: int = 25,
    normal_episodes: int = 100,
) -> dict[str, object]:
    """Run the deterministic 4x25 gate and save only successful demonstrations."""
    output_dir.mkdir(parents=True, exist_ok=False)
    episode_dir = output_dir / "episodes"
    episode_dir.mkdir()
    env = HerdingEnv(str(pgm_path), seed=base_seed, scenario="corner")
    rows: list[dict[str, object]] = []
    seed_manifest: list[dict[str, object]] = []
    nan_count = 0
    invalid_target_count = 0
    collision_attempts = 0

    try:
        for corner_id, corner_name in enumerate(HerdingEnv.CORNER_NAMES):
            for episode_index in range(episodes_per_corner):
                episode_seed = base_seed + corner_id * 10_000 + episode_index
                observation, _ = env.reset(
                    seed=episode_seed, options={"corner_id": corner_id}
                )
                observations: list[np.ndarray] = []
                actions: list[np.ndarray] = []
                rewards: list[float] = []
                episode_nan = not bool(np.isfinite(observation).all())
                episode_invalid_target = False
                terminated = truncated = False
                info: dict[str, object] = {}
                while not (terminated or truncated):
                    expert_action = _expert_transformer_action(env)
                    observations.append(observation.copy())
                    observation, reward, terminated, truncated, info = env.step(
                        expert_action
                    )
                    teaching_action = np.asarray(
                        info["teaching_action_normalized"], dtype=np.float32
                    )
                    actions.append(teaching_action.copy())
                    rewards.append(float(reward))
                    episode_nan = episode_nan or not bool(
                        np.isfinite(observation).all()
                        and np.isfinite(teaching_action).all()
                        and math.isfinite(float(reward))
                    )
                    if env.opening_target is not None:
                        episode_invalid_target = episode_invalid_target or not env.map.is_free(
                            Point2D(
                                float(env.opening_target[0]),
                                float(env.opening_target[1]),
                            ),
                            radius_m=env.config.hunter_radius_m,
                        )

                metrics = dict(info["episode_metrics"])
                metrics.update(
                    {
                        "demonstration_scenario": "corner",
                        "episode_seed": episode_seed,
                        "forced_corner_id": corner_id,
                        "forced_corner_name": corner_name,
                        "nan_detected": episode_nan,
                        "invalid_opening_target": episode_invalid_target,
                    }
                )
                episode_collisions = int(metrics["hunter_collision_attempts"]) + int(
                    metrics["hunter_wall_collision_attempts"]
                )
                collision_attempts += episode_collisions
                nan_count += int(episode_nan)
                invalid_target_count += int(episode_invalid_target)

                dataset_file: str | None = None
                if bool(metrics["success"]) and not episode_nan:
                    dataset_path = episode_dir / (
                        f"{corner_id}_{corner_name}_seed_{episode_seed}.npz"
                    )
                    np.savez_compressed(
                        dataset_path,
                        observations=np.stack(observations).astype(np.uint8),
                        actions=np.stack(actions).astype(np.float32),
                        rewards=np.asarray(rewards, dtype=np.float32),
                        episode_seed=np.asarray(episode_seed, dtype=np.int64),
                        corner_id=np.asarray(corner_id, dtype=np.int64),
                    )
                    dataset_file = str(dataset_path.relative_to(output_dir))
                metrics["teaching_dataset_file"] = dataset_file
                rows.append(metrics)
                seed_manifest.append(
                    {
                        "seed": episode_seed,
                        "scenario": "corner",
                        "corner_id": corner_id,
                        "corner_name": corner_name,
                        "success": bool(metrics["success"]),
                        "dataset_file": dataset_file,
                    }
                )
                print(
                    f"preflight {corner_name} {episode_index + 1}/{episodes_per_corner}: "
                    f"success={bool(metrics['success'])}, "
                    f"time={float(metrics['total_time_s']):.2f}s"
                )
    finally:
        env.close()

    normal_env = HerdingEnv(str(pgm_path), seed=base_seed + 1_000_000, scenario="normal")
    try:
        for episode_index in range(normal_episodes):
            episode_seed = base_seed + 1_000_000 + episode_index
            observation, _ = normal_env.reset(seed=episode_seed)
            observations = []
            actions = []
            rewards = []
            episode_nan = not bool(np.isfinite(observation).all())
            terminated = truncated = False
            info = {}
            while not (terminated or truncated):
                expert_action = _expert_transformer_action(normal_env)
                observations.append(observation.copy())
                observation, reward, terminated, truncated, info = normal_env.step(
                    expert_action
                )
                teaching_action = np.asarray(
                    info["teaching_action_normalized"], dtype=np.float32
                )
                actions.append(teaching_action.copy())
                rewards.append(float(reward))
                episode_nan = episode_nan or not bool(
                    np.isfinite(observation).all()
                    and np.isfinite(teaching_action).all()
                    and math.isfinite(float(reward))
                )

            metrics = dict(info["episode_metrics"])
            metrics.update(
                {
                    "demonstration_scenario": "normal",
                    "episode_seed": episode_seed,
                    "forced_corner_id": None,
                    "forced_corner_name": None,
                    "nan_detected": episode_nan,
                    "invalid_opening_target": False,
                }
            )
            dataset_file = None
            if bool(metrics["success"]) and not episode_nan:
                dataset_path = episode_dir / f"normal_seed_{episode_seed}.npz"
                np.savez_compressed(
                    dataset_path,
                    observations=np.stack(observations).astype(np.uint8),
                    actions=np.stack(actions).astype(np.float32),
                    rewards=np.asarray(rewards, dtype=np.float32),
                    episode_seed=np.asarray(episode_seed, dtype=np.int64),
                    corner_id=np.asarray(-1, dtype=np.int64),
                )
                dataset_file = str(dataset_path.relative_to(output_dir))
            metrics["teaching_dataset_file"] = dataset_file
            rows.append(metrics)
            seed_manifest.append(
                {
                    "seed": episode_seed,
                    "scenario": "normal",
                    "corner_id": None,
                    "corner_name": None,
                    "success": bool(metrics["success"]),
                    "dataset_file": dataset_file,
                }
            )
            print(
                f"preflight normal {episode_index + 1}/{normal_episodes}: "
                f"success={bool(metrics['success'])}, "
                f"time={float(metrics['total_time_s']):.2f}s"
            )
    finally:
        normal_env.close()

    per_corner: dict[str, dict[str, float | int]] = {}
    corner_rows = [row for row in rows if row["demonstration_scenario"] == "corner"]
    normal_rows = [row for row in rows if row["demonstration_scenario"] == "normal"]
    collision_attempts = sum(
        int(row["hunter_collision_attempts"])
        + int(row["hunter_wall_collision_attempts"])
        for row in corner_rows
    )
    invalid_target_count = sum(
        int(bool(row["invalid_opening_target"])) for row in corner_rows
    )
    nan_count = sum(int(bool(row["nan_detected"])) for row in corner_rows)
    total_successes = 0
    corner_gate_passed = True
    required_per_corner = math.ceil(0.92 * episodes_per_corner)
    for corner_name in HerdingEnv.CORNER_NAMES:
        selected = [row for row in corner_rows if row["forced_corner_name"] == corner_name]
        successes = sum(bool(row["success"]) for row in selected)
        total_successes += successes
        passed = successes >= required_per_corner
        corner_gate_passed = corner_gate_passed and passed
        per_corner[corner_name] = {
            "episodes": len(selected),
            "successes": successes,
            "success_rate_percent": 100.0 * successes / max(1, len(selected)),
            "required_successes": required_per_corner,
            "passed": passed,
        }
    corner_episodes = len(corner_rows)
    required_overall = math.ceil(0.95 * corner_episodes)
    passed = bool(
        total_successes >= required_overall
        and corner_gate_passed
        and collision_attempts == 0
        and invalid_target_count == 0
        and nan_count == 0
    )
    summary: dict[str, object] = {
        "passed": passed,
        "base_seed": base_seed,
        "episodes": len(rows),
        "corner_gate_episodes": corner_episodes,
        "corner_gate_successes": total_successes,
        "corner_gate_success_rate_percent": (
            100.0 * total_successes / max(1, corner_episodes)
        ),
        "required_overall_successes": required_overall,
        "episodes_per_corner": episodes_per_corner,
        "required_successes_per_corner": required_per_corner,
        "collision_attempts": collision_attempts,
        "invalid_opening_target_count": invalid_target_count,
        "nan_episode_count": nan_count,
        "per_corner": per_corner,
        "normal_demonstrations": {
            "episodes": len(normal_rows),
            "successes": sum(bool(row["success"]) for row in normal_rows),
            "success_rate_percent": 100.0
            * sum(bool(row["success"]) for row in normal_rows)
            / max(1, len(normal_rows)),
        },
        "dataset": {
            "successful_episodes_only": True,
            "observation_shape": list(env.observation_space.shape),
            "action_shape": list(env.action_space.shape),
            "frame_stack": 4,
            "channels_per_frame": [
                "occupancy", "exit", "measured_animal", "hunter_1", "hunter_2",
                "corner_state", "opening_target",
            ],
        },
        "episodes_detail": rows,
    }
    (output_dir / "seed_manifest.json").write_text(
        json.dumps(seed_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def pretrain_transformer_actor_bc(
    model: PPO,
    dataset_root: Path,
    epochs: int,
    batch_size: int,
    seed: int,
    log_path: Path,
) -> dict[str, object]:
    """Warm-start the pure Transformer actor from successful episode NPZ files."""
    episode_dir = dataset_root / "episodes" if (dataset_root / "episodes").is_dir() else dataset_root
    files = sorted(episode_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No teaching NPZ files found under: {episode_dir}")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(files))
    files = [files[int(index)] for index in order]
    validation_count = max(1, int(round(0.15 * len(files)))) if len(files) > 1 else 0
    validation_files = files[:validation_count]
    training_files = files[validation_count:] or files
    expected_observation_shape = tuple(model.observation_space.shape)
    expected_action_shape = tuple(model.action_space.shape)

    def load_episode(path: Path) -> tuple[np.ndarray, np.ndarray]:
        with np.load(path, allow_pickle=False) as data:
            observations = np.asarray(data["observations"], dtype=np.uint8)
            actions = np.asarray(data["actions"], dtype=np.float32)
        if observations.ndim != 4 or tuple(observations.shape[1:]) != expected_observation_shape:
            raise ValueError(
                f"Observation shape mismatch in {path}: {observations.shape}, "
                f"expected (N, {expected_observation_shape})"
            )
        if actions.ndim != 2 or tuple(actions.shape[1:]) != expected_action_shape:
            raise ValueError(
                f"Action shape mismatch in {path}: {actions.shape}, "
                f"expected (N, {expected_action_shape})"
            )
        if observations.shape[0] != actions.shape[0]:
            raise ValueError(f"Observation/action length mismatch in {path}")
        return observations, actions

    def batch_loss(
        observations: np.ndarray, actions: np.ndarray, training: bool,
    ) -> tuple[float, float, float, int]:
        indices = rng.permutation(len(observations)) if training else np.arange(len(observations))
        total_loss = total_translation = total_rotation = 0.0
        total_samples = 0
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            obs_tensor = torch.as_tensor(
                observations[selected], device=model.device
            )
            target = torch.as_tensor(actions[selected], device=model.device)
            if training:
                model.policy.optimizer.zero_grad(set_to_none=True)
            predicted, _, _ = model.policy(obs_tensor, deterministic=True)
            loss = nn.functional.smooth_l1_loss(predicted, target)
            translation_loss = nn.functional.smooth_l1_loss(
                predicted[:, [0, 2]], target[:, [0, 2]]
            )
            rotation_loss = nn.functional.smooth_l1_loss(
                predicted[:, [1, 3]], target[:, [1, 3]]
            )
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.policy.parameters(), max_norm=1.0)
                model.policy.optimizer.step()
            count = len(selected)
            total_samples += count
            total_loss += float(loss.detach().cpu()) * count
            total_translation += float(translation_loss.detach().cpu()) * count
            total_rotation += float(rotation_loss.detach().cpu()) * count
        denominator = max(1, total_samples)
        return (
            total_loss / denominator,
            total_translation / denominator,
            total_rotation / denominator,
            total_samples,
        )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    best_validation_loss = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        model.policy.set_training_mode(True)
        train_totals = np.zeros(4, dtype=float)
        for file_index in rng.permutation(len(training_files)):
            observations, actions = load_episode(training_files[int(file_index)])
            values = batch_loss(observations, actions, training=True)
            samples = values[3]
            train_totals[:3] += np.asarray(values[:3]) * samples
            train_totals[3] += samples
        train_denominator = max(1.0, train_totals[3])

        model.policy.set_training_mode(False)
        validation_totals = np.zeros(4, dtype=float)
        with torch.no_grad():
            for path in validation_files:
                observations, actions = load_episode(path)
                values = batch_loss(observations, actions, training=False)
                samples = values[3]
                validation_totals[:3] += np.asarray(values[:3]) * samples
                validation_totals[3] += samples
        validation_denominator = max(1.0, validation_totals[3])
        train_loss, train_translation, train_rotation = (
            train_totals[:3] / train_denominator
        )
        if validation_files:
            validation_loss, validation_translation, validation_rotation = (
                validation_totals[:3] / validation_denominator
            )
        else:
            validation_loss, validation_translation, validation_rotation = (
                train_loss, train_translation, train_rotation
            )
        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_translation_loss": float(train_translation),
            "train_rotation_loss": float(train_rotation),
            "validation_loss": float(validation_loss),
            "validation_translation_loss": float(validation_translation),
            "validation_rotation_loss": float(validation_rotation),
            "train_samples": int(train_totals[3]),
            "validation_samples": int(validation_totals[3]),
        }
        history.append(row)
        with log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"Transformer BC epoch {epoch}/{epochs}: "
            f"train={train_loss:.7f}, validation={validation_loss:.7f}, "
            f"translation={validation_translation:.7f}, rotation={validation_rotation:.7f}"
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = float(validation_loss)
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.policy.state_dict().items()
            }

    if best_state is not None:
        model.policy.load_state_dict(best_state)
    # PPO should start with fresh Adam moments even though it inherits BC weights.
    model.policy.optimizer.state.clear()
    model.policy.set_training_mode(False)
    return {
        "dataset_root": str(dataset_root),
        "episode_files": len(files),
        "training_episode_files": len(training_files),
        "validation_episode_files": len(validation_files),
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "best_validation_loss": best_validation_loss,
        "last": history[-1],
        "log_path": str(log_path),
    }


def prepare_map(root: Path) -> Path:
    source = root / "clean_map.pgm"
    processed = root / "clean_map_horizontal_center_exit.pgm"
    OccupancyMap.prepare_horizontal_map(
        source_pgm=source,
        output_pgm=processed,
        width_m=5.6,
        height_m=2.1,
        resolution=0.05,
        exit_center_x_m=2.8,
        exit_width_m=0.8,
        exit_side="bottom",
        simplify_rectangular_room=True,
    )
    return processed


def seed_everything(seed: int) -> None:
    """Seed Python-backed libraries and request deterministic Torch kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    set_random_seed(seed, using_cuda=torch.cuda.is_available())
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=False)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False




_WORKER_MAP: OccupancyMap | None = None
_WORKER_SUPERVISOR: HerdingSupervisor | None = None
_WORKER_CONFIG: SimulationConfig | None = None


def _init_worker(processed_pgm: str) -> None:
    global _WORKER_MAP, _WORKER_SUPERVISOR, _WORKER_CONFIG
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
    _WORKER_CONFIG = SimulationConfig()


def _run_task(task: tuple[str, int, float, float, int]) -> dict[str, object]:
    scenario_name, trial_index, animal_x, animal_y, seed = task
    if _WORKER_MAP is None or _WORKER_SUPERVISOR is None or _WORKER_CONFIG is None:
        raise RuntimeError("Worker was not initialized")

    initial_state = InitialState(
        animal_position=np.array([animal_x, animal_y], dtype=float),
        hunter_positions=np.array(
            [
                [0.22, 1.8],
                [_WORKER_MAP.width_m - 0.22, 1.8],
            ],
            dtype=float,
        ),
    )
    simulation = TrialSimulation(
        _WORKER_MAP,
        _WORKER_SUPERVISOR,
        initial_state,
        seed,
        _WORKER_CONFIG,
        save_history=False,
    )
    result = simulation.run()
    result.update(
        {
            "scenario": scenario_name,
            "trial": trial_index,
            "simulation_seed": seed,
        }
    )
    return result


def run_baseline(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parent
    source_pgm = root / "clean_map.pgm"
    processed_pgm = root / "clean_map_horizontal_center_exit.pgm"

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
    occupancy_map.save_preview(root / "clean_map_horizontal_center_exit_preview.png")
    supervisor = HerdingSupervisor(
        occupancy_map,
        ControllerConfig(exit_x_m=2.8, exit_y_m=0.0),
    )
    sim_config = SimulationConfig()

    spawn_centers = {
        "spawn_near_(2.8,1.0)": np.array([2.8, 1.0], dtype=float),
    }
    rng = np.random.default_rng(args.seed)
    tasks: list[tuple[str, int, float, float, int]] = []
    representative: dict[str, tuple[InitialState, int]] = {}

    for scenario_name, spawn_center in spawn_centers.items():
        for trial_index in range(1, args.trials_per_spawn + 1):
            initial_state = generate_initial_state(
                occupancy_map,
                supervisor,
                spawn_center,
                rng,
                sim_config,
            )
            seed = int(rng.integers(0, np.iinfo(np.int32).max))
            tasks.append(
                (
                    scenario_name,
                    trial_index,
                    float(initial_state.animal_position[0]),
                    float(initial_state.animal_position[1]),
                    seed,
                )
            )
            if trial_index == 1:
                representative[scenario_name] = (initial_state, seed)

    start = time.perf_counter()
    results: list[dict[str, object]] = []

    # Recreate the worker pool for each bounded batch. This prevents long-lived
    # OpenCV/Numpy worker state from accumulating across all trials.
    for batch_start in range(0, len(tasks), args.batch_size):
        batch = tasks[batch_start : batch_start + args.batch_size]
        print(
            f"Starting batch {batch_start // args.batch_size + 1}/"
            f"{math.ceil(len(tasks) / args.batch_size)} "
            f"({batch_start + 1}-{batch_start + len(batch)})",
            flush=True,
        )
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(str(processed_pgm),),
        ) as executor:
            futures = [executor.submit(_run_task, task) for task in batch]
            for future in as_completed(futures):
                results.append(future.result())
        print(
            f"Completed batch {batch_start // args.batch_size + 1}; "
            f"collected {len(results)} results",
            flush=True,
        )

    runtime = time.perf_counter() - start
    results.sort(key=lambda row: (str(row["scenario"]), int(row["trial"])))
    summary = summarize(results)
    summary["monte_carlo_runtime_s"] = runtime
    summary["parallel_workers"] = args.workers
    summary["map"] = {
        "source_pgm": str(source_pgm),
        "processed_pgm": str(processed_pgm),
        "width_m": occupancy_map.width_m,
        "height_m": occupancy_map.height_m,
        "resolution_m_per_px": occupancy_map.metadata.resolution,
        "single_exit": {"x": 2.8, "y": 0.0, "radius_m": 0.4},
    }

    results_csv = root / "pgm_controller_500_results.csv"
    with results_csv.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    summary_json = root / "pgm_controller_500_summary.json"
    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    scenario_keys = ["spawn_near_(2.8,1.0)", "overall"]
    labels = ["Spawn near (2.8,1.0)", "Overall"]
    entries = [summary["scenarios"][key] for key in scenario_keys]
    x = np.arange(len(entries))

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    bars = ax.bar(x, [entry["success_rate_percent"] for entry in entries])
    for bar in bars:
        value = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.8, f"{value:.1f}%", ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Success rate (%)")
    ax.set_title(f"Single center-exit PGM map: {len(results)}-trial success rate")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(root / "pgm_controller_500_success_rate.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    width = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    means = [entry["total_time"]["mean"] for entry in entries]
    rms_values = [entry["total_time"]["rms"] for entry in entries]
    bars_a = ax.bar(x - width / 2, means, width, label="Mean total time")
    bars_b = ax.bar(x + width / 2, rms_values, width, label="RMS total time")
    for bars_set in (bars_a, bars_b):
        for bar in bars_set:
            value = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.08, f"{value:.2f}s", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Time (s)")
    ax.set_title("PGM controller: mean and RMS completion time")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(root / "pgm_controller_500_mean_rms.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    for scenario_name, (initial_state, seed) in representative.items():
        simulation = TrialSimulation(
            occupancy_map,
            supervisor,
            initial_state,
            seed,
            sim_config,
            save_history=True,
        )
        trial_result = simulation.run()
        safe_name = scenario_name.replace("(", "").replace(")", "").replace(",", "_")
        draw_trajectory(
            simulation,
            occupancy_map,
            supervisor,
            (
                f"{scenario_name}: single center exit, "
                f"success={trial_result['success']}, total={trial_result['total_time_s']:.2f}s"
            ),
            root / f"{safe_name}_pgm_controller_trajectory.png",
        )

    print("=" * 88)
    print(f"{len(results)} trials with {args.workers} workers")
    print(f"Map: {occupancy_map.width_m:.2f}m x {occupancy_map.height_m:.2f}m")
    print("Single exit: (2.80, 0.00), radius 0.40m")
    for key, label in zip(scenario_keys, labels):
        entry = summary["scenarios"][key]
        print(f"[{label}]")
        print(
            f"  success={entry['successes']}/{entry['trials']} "
            f"({entry['success_rate_percent']:.2f}%)"
        )
        print(
            f"  total mean/RMS={entry['total_time']['mean']:.3f}s / "
            f"{entry['total_time']['rms']:.3f}s"
        )
        print(
            f"  drive mean/RMS={entry['drive_time']['mean']:.3f}s / "
            f"{entry['drive_time']['rms']:.3f}s"
        )
        print(
            f"  exit progress speed={entry['exit_progress_speed']['mean']:.3f}m/s, "
            f"path efficiency={entry['path_efficiency']['mean']:.3f}"
        )
        print(
            f"  path failures={entry['path_plan_failures']}, "
            f"max spacing error={entry['spacing_error_max_m']:.9f}m"
        )
    print(f"Monte Carlo wall runtime: {runtime:.3f}s")
    print("=" * 88)
    print(f"Results: {results_csv}")
    print(f"Summary: {summary_json}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("train", "eval", "baseline", "preflight"),
        default="baseline",
    )
    parser.add_argument(
        "--scenario", choices=("normal", "corner", "mixed"), default="normal"
    )
    parser.add_argument("--architecture", choices=("transformer", "cnn"), default="transformer")
    parser.add_argument("--model-path", type=Path, default=Path("herding_cnn_ppo.zip"))
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=Path("training_logs"))
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--eval-episodes", type=int, default=500)
    parser.add_argument("--validation-episodes", type=int, default=100)
    parser.add_argument("--eval-freq", type=int, default=50_000)
    parser.add_argument("--trials-per-spawn", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--preflight-output", type=Path, default=None)
    parser.add_argument("--preflight-episodes-per-corner", type=int, default=25)
    parser.add_argument("--preflight-normal-episodes", type=int, default=100)
    parser.add_argument("--transformer-bc-data", type=Path, default=None)
    parser.add_argument("--transformer-bc-epochs", type=int, default=20)
    parser.add_argument("--transformer-bc-batch-size", type=int, default=256)
    args = parser.parse_args()
    seed_everything(args.seed)

    root = Path(__file__).resolve().parent
    processed_pgm = prepare_map(root)
    model_path = args.model_path if args.model_path.is_absolute() else root / args.model_path

    if args.mode == "baseline":
        run_baseline(args)
        return

    if args.mode == "preflight":
        if args.preflight_episodes_per_corner <= 0 or args.preflight_normal_episodes < 0:
            raise ValueError(
                "preflight corner episodes must be positive and normal episodes non-negative"
            )
        if args.preflight_output is None:
            output_dir = (
                root / "training_logs"
                / f"transformer_preflight_seed_{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
            )
        else:
            output_dir = (
                args.preflight_output
                if args.preflight_output.is_absolute()
                else root / args.preflight_output
            )
        summary = run_transformer_corner_preflight(
            processed_pgm,
            output_dir,
            base_seed=args.seed,
            episodes_per_corner=args.preflight_episodes_per_corner,
            normal_episodes=args.preflight_normal_episodes,
        )
        print(json.dumps(
            {key: value for key, value in summary.items() if key != "episodes_detail"},
            ensure_ascii=False,
            indent=2,
        ))
        print(f"Transformer preflight: {output_dir}")
        if not bool(summary["passed"]):
            raise SystemExit(2)
        return

    if args.mode == "train":
        if args.transformer_bc_data is not None:
            if args.architecture != "transformer":
                raise ValueError("--transformer-bc-data requires --architecture transformer")
            if args.scenario != "mixed":
                raise ValueError(
                    "Transformer BC curriculum requires --scenario mixed"
                )
            if args.resume_from is not None:
                raise ValueError(
                    "Fresh Transformer BC warm-start cannot be combined with --resume-from"
                )
            if args.transformer_bc_epochs <= 0 or args.transformer_bc_batch_size <= 0:
                raise ValueError("Transformer BC epochs and batch size must be positive")
        log_root = args.log_dir if args.log_dir.is_absolute() else root / args.log_dir
        run_log_dir = log_root / f"{args.scenario}_seed_{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
        run_log_dir.mkdir(parents=True, exist_ok=False)
        worker_seeds = [args.seed + 10_000 * worker_id for worker_id in range(args.workers)]
        validation_seed = args.seed + 1_000_000
        training_metadata = {
            "base_seed": args.seed,
            "scenario": args.scenario,
            "architecture": args.architecture,
            "worker_seeds": worker_seeds,
            "worker_episode_seed_rule": "worker_seed + episode_index",
            "validation_seed_start": validation_seed,
            "validation_episodes": args.validation_episodes,
            "validation_frequency_steps": args.eval_freq,
            "total_timesteps": args.total_timesteps,
            "workers": args.workers,
            "model_path": str(model_path),
            "resume_from": str(args.resume_from) if args.resume_from is not None else None,
            "transformer_bc": {
                "dataset": (
                    str(args.transformer_bc_data)
                    if args.transformer_bc_data is not None else None
                ),
                "epochs": args.transformer_bc_epochs,
                "batch_size": args.transformer_bc_batch_size,
                "loss": "Huber/SmoothL1",
            },
            "corner_control": {
                "filtered_enter_radius_m": HerdingEnv.CORNER_ENTER_RADIUS_M,
                "filtered_release_radius_m": HerdingEnv.CORNER_RELEASE_RADIUS_M,
                "normal_timeout_s": HerdingEnv.NORMAL_TIMEOUT_S,
                "corner_latched_timeout_s": HerdingEnv.CORNER_TIMEOUT_S,
                "opening_max_time_s": HerdingEnv.OPENING_MAX_TIME_S,
                "opening_cooldown_s": HerdingEnv.OPENING_COOLDOWN_S,
                "corner_terminal_reward": "100 * max(0, 1 - success_time_s / 60)",
                "success_checked_before_timeout": True,
            },
            "spacing_control": {
                "target_m": 1.2,
                "tolerance_m": HerdingEnv.SPACING_TOLERANCE_M,
                "accuracy_reward_per_second": (
                    HerdingEnv.SPACING_ACCURACY_REWARD_PER_SECOND
                ),
                "accuracy_reward": (
                    "0.2 * dt * max(0, 1 - abs(spacing - 1.2) / 0.10)"
                ),
                "outside_tolerance_bonus": 0.0,
            },
            "torch_deterministic_algorithms": True,
            "cuda_available": torch.cuda.is_available(),
            "ppo": {
                "n_steps": 2048,
                "batch_size": 256,
                "learning_rate": 3e-4,
                "gamma": 0.995,
                "gae_lambda": 0.95,
                "clip_range": 0.2,
                "ent_coef": 0.01,
            },
        }
        (run_log_dir / "training_config.json").write_text(
            json.dumps(training_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        env_fns = [
            _make_env(processed_pgm, worker_seed, args.scenario)
            for worker_seed in worker_seeds
        ]
        vector_env = SubprocVecEnv(env_fns) if args.workers > 1 else DummyVecEnv(env_fns)
        if args.architecture == "transformer":
            extractor_class = HerdingTransformer
            extractor_kwargs = {
                "features_dim": 256,
                "patch_size": 7,
                "embed_dim": 256,
                "depth": 6,
                "num_heads": 8,
                "mlp_dim": 1024,
                "dropout": 0.1,
            }
        else:
            extractor_class = HerdingCNN
            extractor_kwargs = {"features_dim": 256}
        policy_kwargs = {
            "features_extractor_class": extractor_class,
            "features_extractor_kwargs": extractor_kwargs,
            "normalize_images": False,
        }
        if args.resume_from is not None:
            resume_path = args.resume_from if args.resume_from.is_absolute() else root / args.resume_from
            model = PPO.load(str(resume_path), env=vector_env, device="auto")
            print(f"Resuming model: {resume_path} at {model.num_timesteps} timesteps")
        else:
            model = PPO(
                "CnnPolicy",
                vector_env,
                n_steps=2048,
                batch_size=256,
                learning_rate=3e-4,
                gamma=0.995,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                policy_kwargs=policy_kwargs,
                seed=args.seed,
                verbose=1,
                tensorboard_log=None,
            )
        if args.transformer_bc_data is not None:
            bc_data = (
                args.transformer_bc_data
                if args.transformer_bc_data.is_absolute()
                else root / args.transformer_bc_data
            )
            preflight_summary_path = bc_data / "summary.json"
            if not preflight_summary_path.exists():
                raise FileNotFoundError(
                    f"Transformer BC data must include preflight summary: {preflight_summary_path}"
                )
            preflight_summary = json.loads(
                preflight_summary_path.read_text(encoding="utf-8")
            )
            if (
                not bool(preflight_summary.get("passed"))
                or int(preflight_summary.get("corner_gate_episodes", 0)) < 100
                or int(
                    preflight_summary.get("normal_demonstrations", {}).get(
                        "episodes", 0
                    )
                ) < 100
            ):
                raise RuntimeError(
                    "Transformer BC requires a passed 100-corner + 100-normal preflight"
                )
            bc_summary = pretrain_transformer_actor_bc(
                model,
                bc_data,
                epochs=args.transformer_bc_epochs,
                batch_size=args.transformer_bc_batch_size,
                seed=args.seed,
                log_path=run_log_dir / "transformer_bc_loss.jsonl",
            )
            model.save(str(run_log_dir / "transformer_bc_warmstart.zip"))
            (run_log_dir / "transformer_bc_summary.json").write_text(
                json.dumps(bc_summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        log_formats = ["stdout", "csv", "json"]
        if importlib.util.find_spec("tensorboard") is not None:
            log_formats.append("tensorboard")
        model.set_logger(configure(str(run_log_dir), log_formats))
        callback = SuccessEvalCallback(
            processed_pgm,
            model_path,
            eval_freq=args.eval_freq,
            episodes=args.validation_episodes,
            seed=validation_seed,
            log_dir=run_log_dir,
            scenario=args.scenario,
        )
        checkpoint_callback = CheckpointCallback(
            save_freq=max(1, 50_000 // args.workers),
            save_path=str(run_log_dir / "checkpoints"),
            name_prefix="ppo_periodic",
            save_replay_buffer=False,
            save_vecnormalize=False,
        )
        last_path = model_path.with_name(
            f"{model_path.stem}_last{model_path.suffix}"
        )
        try:
            model.learn(
                total_timesteps=args.total_timesteps,
                callback=CallbackList([checkpoint_callback, callback]),
                reset_num_timesteps=args.resume_from is None,
            )
            model.save(str(last_path))
            if callback.best_success_rate < 0.0:
                model.save(str(model_path))
        except KeyboardInterrupt:
            emergency_path = model_path.with_name(
                f"{model_path.stem}_emergency{model_path.suffix}"
            )
            model.save(str(emergency_path))
            print(f"Emergency model: {emergency_path}")
            raise
        finally:
            vector_env.close()
        print(f"Best model: {model_path}")
        print(f"Last model: {last_path}")
        print(f"Training logs: {run_log_dir}")
        return

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    model = PPO.load(str(model_path), device="auto")
    case_output_dir = root / "evaluation_cases" / f"{args.scenario}_{time.strftime('%Y%m%d_%H%M%S')}"
    if args.scenario == "mixed":
        normal_metrics = evaluate_policy(
            model,
            processed_pgm,
            args.eval_episodes,
            args.seed + 2_000_000,
            "normal",
            case_output_dir=case_output_dir / "normal",
        )
        corner_metrics = evaluate_policy(
            model,
            processed_pgm,
            args.eval_episodes,
            args.seed + 3_000_000,
            "corner",
            case_output_dir=case_output_dir / "corner",
        )
        metrics = {
            "scenario": "mixed",
            "normal": normal_metrics,
            "corner": corner_metrics,
            "minimum_success_rate_percent": min(
                float(normal_metrics["success_rate_percent"]),
                float(corner_metrics["success_rate_percent"]),
            ),
        }
    else:
        metrics = evaluate_policy(
            model, processed_pgm, args.eval_episodes, args.seed + 2_000_000,
            args.scenario, case_output_dir=case_output_dir,
        )
    output = root / "herding_cnn_ppo_evaluation.json"
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in metrics.items() if key != "episodes_detail"}, indent=2))
    print(f"Evaluation: {output}")


if __name__ == "__main__":
    main()
