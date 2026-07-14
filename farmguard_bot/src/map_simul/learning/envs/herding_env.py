from __future__ import annotations

from pathlib import Path
import math

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from herding_control import ControllerConfig, HerdingSupervisor, OccupancyMap, Point2D, Pose2D
from herding_control.simulation import InitialState, SimulationConfig, TrialSimulation, generate_initial_state
from learning.config import LearningConfig
from learning.corner_control import CORNER_NAMES, CornerOpeningController
from learning.features import build_observation, pair_order_to_expert_action
from learning.normalization import NormalizationStats
from learning.safety import ActionProjector


class LearningHerdingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        map_path: Path,
        scenario: str = "mixed",
        seed: int = 20260710,
        normalization: NormalizationStats | None = None,
    ) -> None:
        super().__init__()
        if scenario not in ("normal", "corner", "mixed"):
            raise ValueError("scenario must be normal, corner, or mixed")
        self.map_path = Path(map_path)
        self.config = LearningConfig(seed=seed)
        # A dynamically detected corner extends the same episode to 60 s.
        self.sim_config = SimulationConfig(max_drive_time_s=self.config.corner_episode_time_s)
        self.map = OccupancyMap.from_pgm(self.map_path, self.config.resolution_m)
        self.supervisor = HerdingSupervisor(
            self.map, ControllerConfig(exit_x_m=self.config.exit_x_m, exit_y_m=self.config.exit_y_m)
        )
        self.projector = ActionProjector(self.map, self.supervisor, self.config)
        self.corner_controller = CornerOpeningController(self.map, self.config)
        self.scenario = scenario
        self.base_seed = int(seed)
        self.episode_index = 0
        self.normalization = normalization
        self.observation_space = spaces.Box(
            -10.0, 10.0, shape=(self.config.observation_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.simulation: TrialSimulation | None = None
        self.previous_animal = np.zeros(2)
        self.previous_action = np.zeros(3, dtype=np.float32)
        self.last_executed_action = np.zeros(3, dtype=np.float32)
        self.fallback_count = 0
        self.projection_count = 0
        self.hunter_collision_attempts = 0
        self.map_out_of_bounds_targets = 0
        self.unsafe_target_attempts = 0
        self.nan_count = 0
        self.spacing_error_sum_m = 0.0
        self.spacing_error_max_m = 0.0
        self.spacing_measurement_count = 0
        self.spacing_accuracy_reward_sum = 0.0
        self.spacing_within_tolerance_count = 0
        self.initial_scenario = "normal"
        self.initial_corner_name: str | None = None

    def _corner_state(
        self, rng: np.random.Generator, corner_index: int | None = None
    ) -> InitialState:
        index = int(rng.integers(0, 4)) if corner_index is None else int(corner_index)
        if index not in range(4):
            raise ValueError("corner_index must be in [0, 3]")
        left, bottom = index in (0, 2), index in (0, 1)
        inward = np.array([1.0 if left else -1.0, 1.0 if bottom else -1.0])
        # Keep the noisy filtered measurement inside the 0.70 m detection radius.
        animal = np.array(
            [
                rng.uniform(0.18, 0.36)
                if left
                else self.map.width_m - rng.uniform(0.18, 0.36),
                rng.uniform(0.18, 0.36)
                if bottom
                else self.map.height_m - rng.uniform(0.18, 0.36),
            ]
        )
        center = animal + 0.70 * inward
        lateral = np.array([-inward[1], inward[0]]) / math.sqrt(2.0)
        hunters = np.vstack([center - 0.6 * lateral, center + 0.6 * lateral])
        for hunter_id, point in enumerate(hunters):
            nearest = self.map.nearest_free(
                Point2D(float(point[0]), float(point[1])), self.config.hunter_radius_m
            )
            hunters[hunter_id] = [nearest.x, nearest.y]
        self.initial_corner_name = CORNER_NAMES[index]
        return InitialState(animal, hunters)

    def _raw_observation(self) -> np.ndarray:
        assert self.simulation is not None
        velocity = (self.simulation.animal_position - self.previous_animal) / self.config.dt
        state = self.corner_controller.state
        return build_observation(
            self.map,
            self.supervisor,
            self.simulation.hunter_positions,
            self.simulation.hunter_yaws,
            self.simulation.filtered_animal,
            velocity,
            "active",
            True,
            self.config,
            nearest_corner_distance=state.nearest_corner_distance_m,
            corner_active=state.corner_active,
            opening_phase=state.opening_phase,
            opening_hunter_id=state.opening_hunter_id,
        )

    def _observation(self) -> np.ndarray:
        raw = self._raw_observation()
        if self.normalization:
            if self.normalization.mean.shape != raw.shape:
                raise ValueError(
                    "Normalization observation dimension mismatch; start a fresh 70 cm-corner run"
                )
            return self.normalization.normalize(raw)
        return np.clip(raw, -10, 10).astype(np.float32)

    def _reset_counters(self) -> None:
        self.previous_action[:] = 0.0
        self.last_executed_action[:] = 0.0
        self.fallback_count = 0
        self.projection_count = 0
        self.hunter_collision_attempts = 0
        self.map_out_of_bounds_targets = 0
        self.unsafe_target_attempts = 0
        self.nan_count = 0
        self.spacing_error_sum_m = 0.0
        self.spacing_error_max_m = 0.0
        self.spacing_measurement_count = 0
        self.spacing_accuracy_reward_sum = 0.0
        self.spacing_within_tolerance_count = 0

    def _spacing_accuracy_reward(self, spacing_error_m: float) -> float:
        quality = max(
            0.0,
            1.0 - float(spacing_error_m) / self.config.spacing_tolerance_m,
        )
        return self.config.spacing_accuracy_reward_per_second * self.config.dt * quality

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        episode_seed = int(seed) if seed is not None else self.base_seed + self.episode_index
        self.episode_index += 1
        rng = np.random.default_rng(episode_seed)
        options = options or {}
        scenario = self.scenario
        if scenario == "mixed":
            scenario = "corner" if rng.random() < 0.5 else "normal"
        self.initial_scenario = scenario
        self.initial_corner_name = None
        if scenario == "corner":
            forced_corner = options.get("corner_index")
            if "corner_name" in options:
                forced_corner = CORNER_NAMES.index(str(options["corner_name"]))
            state = self._corner_state(rng, forced_corner)
        else:
            state = generate_initial_state(
                self.map,
                self.supervisor,
                np.array([2.8, 1.0]),
                rng,
                self.sim_config,
            )
        self.simulation = TrialSimulation(
            self.map,
            self.supervisor,
            state,
            int(rng.integers(0, np.iinfo(np.int32).max)),
            self.sim_config,
        )
        self.simulation.reset_rl()
        self.previous_animal = self.simulation.animal_position.copy()
        self._reset_counters()
        self.corner_controller.reset()
        corner_state = self.corner_controller.update(
            self.simulation.filtered_animal,
            self.simulation.hunter_positions,
            elapsed_s=0.0,
        )
        info = {
            "episode_seed": episode_seed,
            "scenario": scenario,
            "initial_corner": self.initial_corner_name,
            "corner": corner_state.latched_corner_name,
            "corner_active": corner_state.corner_active,
            "corner_latched": corner_state.corner_latched,
        }
        return self._observation(), info

    def _base_expert_action(self) -> np.ndarray:
        assert self.simulation is not None
        poses = tuple(
            Pose2D(float(point[0]), float(point[1]), float(yaw))
            for point, yaw in zip(
                self.simulation.hunter_positions, self.simulation.hunter_yaws
            )
        )
        animal = Point2D(
            float(self.simulation.filtered_animal[0]),
            float(self.simulation.filtered_animal[1]),
        )
        order = self.supervisor.plan_pair_orders(
            poses, animal, phase="active", plan_paths=False
        )
        return pair_order_to_expert_action(
            poses,
            order,
            self.config.dt,
            self.config.hunter_spacing_m,
            self.config.max_hunter_speed_mps,
            self.config.max_formation_omega_radps,
        )

    def teaching_action(self) -> tuple[np.ndarray, str]:
        """Return the label that is actually authoritative at this frame."""
        assert self.simulation is not None
        base = self._base_expert_action()
        action, overridden = self.corner_controller.priority_action(
            base, self.simulation.hunter_positions, record=False
        )
        return action, "opening" if overridden else "active"

    def _targets_in_bounds(self, targets: np.ndarray) -> bool:
        return bool(
            np.all(targets[:, 0] >= 0.0)
            and np.all(targets[:, 0] <= self.map.width_m)
            and np.all(targets[:, 1] >= 0.0)
            and np.all(targets[:, 1] <= self.map.height_m)
        )

    def step(self, action: np.ndarray):
        assert self.simulation is not None
        proposed = np.asarray(action, dtype=float).reshape(3)
        if not np.isfinite(proposed).all():
            self.nan_count += 1
        previous_distance = float(
            np.linalg.norm(
                self.simulation.animal_position
                - np.array([self.config.exit_x_m, self.config.exit_y_m])
            )
        )
        executed, opening_override = self.corner_controller.priority_action(
            proposed, self.simulation.hunter_positions
        )
        projected = self.projector.project(
            executed,
            self.simulation.hunter_positions,
            self.simulation.hunter_yaws,
            self.simulation.filtered_animal,
        )
        self.fallback_count += int(projected.fallback_used)
        self.projection_count += int(projected.projection_applied)
        targets = np.vstack([projected.hunter1_target, projected.hunter2_target])
        finite_targets = bool(np.isfinite(targets).all())
        if not finite_targets:
            self.nan_count += 1
        if not self._targets_in_bounds(np.nan_to_num(targets)):
            self.map_out_of_bounds_targets += 1
        spacing = float(np.linalg.norm(targets[1] - targets[0])) if finite_targets else 0.0
        collision = finite_targets and spacing < 2.0 * self.config.hunter_radius_m
        if collision:
            self.hunter_collision_attempts += 1
        free_targets = finite_targets and all(
            self.map.is_free(
                Point2D(float(point[0]), float(point[1])), self.config.hunter_radius_m
            )
            for point in targets
        )
        if not free_targets:
            self.unsafe_target_attempts += 1
        if finite_targets and not collision and free_targets and self._targets_in_bounds(targets):
            self.simulation.hunter_positions = targets

        for hunter_id in range(2):
            delta = self.simulation.animal_position - self.simulation.hunter_positions[hunter_id]
            self.simulation.hunter_yaws[hunter_id] = math.atan2(delta[1], delta[0])
        self.previous_animal = self.simulation.animal_position.copy()
        self.simulation.rl_step_count += 1
        previous_wall_frames = self.simulation.wall_blocked_frames
        self.simulation._move_animal(siren_detected=True)
        self.simulation._observe_animal(stationary=False)
        self.simulation.drive_time_s = self.simulation.rl_step_count * self.config.dt
        corner_state = self.corner_controller.update(
            self.simulation.filtered_animal,
            self.simulation.hunter_positions,
            self.simulation.drive_time_s,
        )

        current_distance = float(
            np.linalg.norm(
                self.simulation.animal_position
                - np.array([self.config.exit_x_m, self.config.exit_y_m])
            )
        )
        actual_spacing = float(
            np.linalg.norm(
                self.simulation.hunter_positions[1] - self.simulation.hunter_positions[0]
            )
        )
        spacing_error = abs(actual_spacing - self.config.hunter_spacing_m)
        spacing_accuracy_reward = self._spacing_accuracy_reward(spacing_error)
        self.spacing_error_sum_m += spacing_error
        self.spacing_error_max_m = max(self.spacing_error_max_m, spacing_error)
        self.spacing_measurement_count += 1
        self.spacing_accuracy_reward_sum += spacing_accuracy_reward
        self.spacing_within_tolerance_count += int(
            spacing_error <= self.config.spacing_tolerance_m
        )
        action_change = float(
            np.sum((projected.projected_action - self.previous_action) ** 2)
        )
        self.previous_action = projected.projected_action.copy()
        self.last_executed_action = np.asarray(executed, dtype=np.float32).copy()
        success = bool(self.simulation._success())
        time_limit = (
            self.config.corner_episode_time_s
            if corner_state.corner_latched
            else self.config.max_episode_time_s
        )
        timeout = bool(not success and self.simulation.drive_time_s >= time_limit)

        dense_reward = (
            10.0 * (previous_distance - current_distance)
            - spacing_error
            + spacing_accuracy_reward
            - 0.05 * action_change
            - 0.01
        )
        terminal_reward = 0.0
        corner_time_reward = 0.0
        if success:
            if corner_state.corner_latched:
                corner_time_reward = self.config.corner_time_reward_max * max(
                    0.0, 1.0 - self.simulation.drive_time_s / self.config.corner_episode_time_s
                )
                terminal_reward = corner_time_reward
            else:
                terminal_reward = 100.0
        elif timeout and not corner_state.corner_latched:
            terminal_reward = -20.0
        reward = dense_reward + terminal_reward

        info = {
            "phase": "opening" if opening_override else "active",
            "animal_to_exit_distance": current_distance,
            "formation_spacing_error": abs(
                actual_spacing - self.config.hunter_spacing_m
            ),
            "spacing_error_mean_m": self.spacing_error_sum_m
            / max(1, self.spacing_measurement_count),
            "spacing_error_max_m": self.spacing_error_max_m,
            "spacing_tolerance_m": self.config.spacing_tolerance_m,
            "spacing_within_tolerance": bool(
                spacing_error <= self.config.spacing_tolerance_m
            ),
            "spacing_within_tolerance_rate_percent": 100.0
            * self.spacing_within_tolerance_count
            / max(1, self.spacing_measurement_count),
            "spacing_accuracy_reward": spacing_accuracy_reward,
            "spacing_accuracy_reward_mean": self.spacing_accuracy_reward_sum
            / max(1, self.spacing_measurement_count),
            "fallback_used": projected.fallback_used,
            "fallback_count": self.fallback_count,
            "projection_count": self.projection_count,
            "path_found": projected.path_found,
            "success": success,
            "termination_reason": "success" if success else "timeout" if timeout else "running",
            "scenario": "corner" if corner_state.corner_latched else self.initial_scenario,
            "initial_corner": self.initial_corner_name,
            "corner": corner_state.latched_corner_name,
            "nearest_corner": corner_state.nearest_corner_name,
            "nearest_corner_distance_m": corner_state.nearest_corner_distance_m,
            "corner_active": corner_state.corner_active,
            "corner_latched": corner_state.corner_latched,
            "corner_detection_time_s": corner_state.detection_time_s,
            "opening_phase": corner_state.opening_phase,
            "opening_override": opening_override,
            "opening_hunter_id": corner_state.opening_hunter_id,
            "opening_duration_s": self.corner_controller.opening_duration_s,
            "opening_retry_count": corner_state.opening_retry_count,
            "opening_success": corner_state.opening_success,
            "opening_path_found": corner_state.path_found,
            "opening_fallback_count": self.corner_controller.fallback_count,
            "opening_action_error_mean": self.corner_controller.opening_action_error_mean,
            "corner_time_reward": corner_time_reward,
            "dense_reward": dense_reward,
            "terminal_reward": terminal_reward,
            "time_limit_s": time_limit,
            "hunter_collision_attempts": self.hunter_collision_attempts,
            "map_out_of_bounds_targets": self.map_out_of_bounds_targets,
            "unsafe_target_attempts": self.unsafe_target_attempts,
            "nan_count": self.nan_count,
            "wall_blocked_frames": self.simulation.wall_blocked_frames,
            "animal_wall_blocked": self.simulation.wall_blocked_frames > previous_wall_frames,
        }
        return self._observation(), float(reward), success, timeout, info
