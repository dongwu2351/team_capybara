from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from .controller import HerdingSupervisor
from .map_model import OccupancyMap
from .types import PairOrder, Point2D, Pose2D


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else np.zeros_like(vector)


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _angle(vector: np.ndarray) -> float:
    return math.atan2(float(vector[1]), float(vector[0]))


def _limit_norm(vector: np.ndarray, maximum: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector if norm <= maximum or norm < 1e-12 else vector * (maximum / norm)


@dataclass
class SimulationConfig:
    update_hz: float = 30.0
    observation_settle_time_s: float = 0.70
    formation_dwell_time_s: float = 0.40
    max_formation_time_s: float = 35.0
    max_drive_time_s: float = 20.0

    hunter_speed_mps: float = 0.30
    hunter_spacing_m: float = 1.20
    hunter_radius_m: float = 0.20
    animal_visual_range_from_surface_m: float = 10.0
    hunter_angular_speed_radps: float = 1.50

    animal_forward_speed_mps: float = 0.60
    animal_turn_speed_mps: float = 0.40
    action_hold_time_s: float = 0.10
    minimum_turn_radius_m: float = 2.00
    probability_forward: float = 0.50
    probability_left: float = 0.25
    probability_right: float = 0.25

    initial_heading_sigma_deg: float = 15.0
    initial_heading_limit_deg: float = 45.0
    steering_time_constant_s: float = 1.20
    side_steering_correction_gain: float = 0.35
    siren_exit_bias: float = 0.78
    siren_away_bias: float = 0.22

    measurement_sigma_m: float = 0.10 / 3.0
    measurement_max_error_m: float = 0.10
    moving_position_filter_alpha: float = 0.18

    animal_clearance_steer_distance_m: float = 0.25
    animal_radius_m: float = 0.0
    exit_success_radius_m: float = 0.40
    exit_success_size_m: float = 0.80

    animal_spawn_radius_m: float = 1.0
    hunter_spawn_clearance_m: float = 0.22

    @property
    def dt(self) -> float:
        return 1.0 / self.update_hz

    @property
    def action_hold_frames(self) -> int:
        return max(1, int(round(self.action_hold_time_s * self.update_hz)))


@dataclass
class InitialState:
    animal_position: np.ndarray
    hunter_positions: np.ndarray


class TrialSimulation:
    def __init__(
        self,
        occupancy_map: OccupancyMap,
        supervisor: HerdingSupervisor,
        initial_state: InitialState,
        seed: int,
        config: SimulationConfig | None = None,
        save_history: bool = False,
    ) -> None:
        self.map = occupancy_map
        self.supervisor = supervisor
        self.config = config or SimulationConfig()
        self.rng = np.random.default_rng(seed)
        self.save_history = save_history

        self.initial_state = InitialState(
            animal_position=initial_state.animal_position.copy(),
            hunter_positions=initial_state.hunter_positions.copy(),
        )
        self.animal_position = initial_state.animal_position.copy()
        self.hunter_positions = initial_state.hunter_positions.copy()
        self.hunter_yaws = np.zeros(2, dtype=float)

        self.phase = "observe"
        self.measurements: list[np.ndarray] = []
        self.filtered_animal = self.animal_position.copy()
        self.formation_order: PairOrder | None = None
        self.formation_paths: list[list[np.ndarray]] = [[], []]
        self.formation_path_indices = [0, 0]
        self.formation_move_order = [0, 1]
        self.active_formation_robot_index = 0
        self.formation_dwell_s = 0.0
        self.formation_time_s = math.nan
        self.drive_time_s = math.nan

        self.animal_heading = np.array([1.0, 0.0], dtype=float)
        self.current_action = "forward"
        self.current_curvature = 0.0
        self.current_speed = self.config.animal_forward_speed_mps
        self.action_frames_remaining = 0
        self.initial_segment_pending = True
        self.initial_heading_offset_deg = math.nan

        self.animal_path_length_m = 0.0
        self.animal_cross_track_max_m = 0.0
        self.initial_drive_position: np.ndarray | None = None
        self.initial_drive_heading: np.ndarray | None = None
        self.minimum_turn_radius_observed_m = math.inf
        self.command_change_count = 0
        self.wall_blocked_frames = 0

        self.maximum_spacing_error_m = 0.0
        self.minimum_normal_alignment = 1.0
        self.control_path_failures = 0
        self.quiet_visual_violation_frames = 0
        self.hunter_collision_attempts = 0
        self.hunter_wall_collision_attempts = 0
        self.spacing_error_sum_m = 0.0
        self.rl_step_count = 0

        self.measurement_error_sum = 0.0
        self.measurement_count = 0
        self.measurement_error_max = 0.0

        self.history: list[dict[str, object]] = []

    def _observe_animal(self, stationary: bool) -> np.ndarray:
        error = _limit_norm(
            self.rng.normal(0.0, self.config.measurement_sigma_m, size=2),
            self.config.measurement_max_error_m,
        )
        measured = self.animal_position + error
        measured[0] = np.clip(measured[0], 0.0, self.map.width_m)
        measured[1] = np.clip(measured[1], 0.0, self.map.height_m)

        if stationary:
            self.measurements.append(measured.copy())
            self.filtered_animal = np.mean(np.vstack(self.measurements), axis=0)
        else:
            alpha = self.config.moving_position_filter_alpha
            self.filtered_animal = (
                (1.0 - alpha) * self.filtered_animal + alpha * measured
            )

        error_norm = float(np.linalg.norm(error))
        self.measurement_error_sum += error_norm
        self.measurement_count += 1
        self.measurement_error_max = max(self.measurement_error_max, error_norm)
        return measured

    def _prepare_formation(self) -> None:
        animal = Point2D(float(self.filtered_animal[0]), float(self.filtered_animal[1]))
        poses = tuple(
            Pose2D(
                float(self.hunter_positions[i, 0]),
                float(self.hunter_positions[i, 1]),
                float(self.hunter_yaws[i]),
            )
            for i in range(2)
        )
        order = self.supervisor.plan_pair_orders(poses, animal, phase="formation")
        self.formation_order = order

        lengths = []
        for hunter_id in range(2):
            path = order.orders[hunter_id].path
            if not path:
                self.control_path_failures += 1
            points = [self.hunter_positions[hunter_id].copy()] + [
                np.array([p.x, p.y], dtype=float) for p in path
            ]
            self.formation_paths[hunter_id] = points[1:]
            length = sum(
                float(np.linalg.norm(points[j] - points[j - 1]))
                for j in range(1, len(points))
            )
            lengths.append(length)

        # The longer route moves first to reduce blocking around the animal keepout.
        self.formation_move_order = sorted(
            range(2),
            key=lambda index: lengths[index],
            reverse=True,
        )
        self.active_formation_robot_index = 0
        self.phase = "formation"

    def _move_one_hunter_on_path(self) -> None:
        if self.formation_order is None:
            return
        if self.active_formation_robot_index >= 2:
            return

        hunter_id = self.formation_move_order[self.active_formation_robot_index]
        path = self.formation_paths[hunter_id]
        index = self.formation_path_indices[hunter_id]

        while index < len(path):
            delta = path[index] - self.hunter_positions[hunter_id]
            distance = float(np.linalg.norm(delta))
            if distance <= 0.012:
                index += 1
                continue
            step = min(self.config.hunter_speed_mps * self.config.dt, distance)
            self.hunter_positions[hunter_id] += _unit(delta) * step
            break

        self.formation_path_indices[hunter_id] = index
        target = self.formation_order.orders[hunter_id].target_pose
        target_xy = np.array([target.x, target.y], dtype=float)

        # A* waypoints are grid-cell centers. After the grid path is complete,
        # close the remaining sub-cell distance to the exact formation target.
        if index >= len(path):
            delta_to_target = target_xy - self.hunter_positions[hunter_id]
            target_distance = float(np.linalg.norm(delta_to_target))
            if target_distance > 0.010:
                step = min(
                    self.config.hunter_speed_mps * self.config.dt,
                    target_distance,
                )
                self.hunter_positions[hunter_id] += _unit(delta_to_target) * step
            else:
                self.hunter_positions[hunter_id] = target_xy
                self.hunter_yaws[hunter_id] = target.yaw
                self.active_formation_robot_index += 1

        # Check quiet visual boundary against the true animal location.
        center_distances = np.linalg.norm(
            self.hunter_positions - self.animal_position[None, :], axis=1
        )
        if np.any(
            center_distances
            < (
                self.config.hunter_radius_m
                + self.config.animal_visual_range_from_surface_m
            )
        ):
            self.quiet_visual_violation_frames += 1

    def _formation_ready(self) -> bool:
        poses = tuple(
            Pose2D(
                float(self.hunter_positions[i, 0]),
                float(self.hunter_positions[i, 1]),
                float(self.hunter_yaws[i]),
            )
            for i in range(2)
        )
        animal = Point2D(float(self.filtered_animal[0]), float(self.filtered_animal[1]))
        return self.supervisor.formation_ready(poses, animal)

    def _sample_truncated_gaussian_deg(self) -> float:
        for _ in range(10000):
            value = float(
                self.rng.normal(0.0, self.config.initial_heading_sigma_deg)
            )
            if abs(value) <= self.config.initial_heading_limit_deg:
                return value
        return float(
            np.clip(
                value,
                -self.config.initial_heading_limit_deg,
                self.config.initial_heading_limit_deg,
            )
        )

    def _start_siren(self, elapsed_s: float) -> None:
        # Snap the achieved pair to an exact 1.2m rigid formation before the
        # active phase. The midpoint and line direction are preserved.
        midpoint = np.mean(self.hunter_positions, axis=0)
        line = _unit(self.hunter_positions[1] - self.hunter_positions[0])
        if float(np.linalg.norm(line)) < 1e-12:
            line = np.array([1.0, 0.0], dtype=float)
        half = self.config.hunter_spacing_m / 2.0
        self.hunter_positions = np.vstack(
            [midpoint - half * line, midpoint + half * line]
        )

        away = _unit(self.animal_position - midpoint)
        offset_deg = self._sample_truncated_gaussian_deg()
        self.initial_heading_offset_deg = offset_deg
        angle = _angle(away) + math.radians(offset_deg)
        self.animal_heading = np.array([math.cos(angle), math.sin(angle)])
        self.current_action = "initial_straight"
        self.current_curvature = 0.0
        self.current_speed = self.config.animal_forward_speed_mps
        self.action_frames_remaining = self.config.action_hold_frames
        self.initial_segment_pending = True
        self.initial_drive_position = self.animal_position.copy()
        self.initial_drive_heading = self.animal_heading.copy()
        self.formation_time_s = elapsed_s
        self.phase = "active"

    def _move_hunters_rigid(self) -> None:
        animal = Point2D(float(self.filtered_animal[0]), float(self.filtered_animal[1]))
        poses = tuple(
            Pose2D(
                float(self.hunter_positions[i, 0]),
                float(self.hunter_positions[i, 1]),
                float(self.hunter_yaws[i]),
            )
            for i in range(2)
        )
        pair_order = self.supervisor.plan_pair_orders(
            poses, animal, phase="active", plan_paths=False
        )
        if any(not order.path_found for order in pair_order.orders):
            self.control_path_failures += 1

        desired = np.array(
            [
                [pair_order.orders[0].target_pose.x, pair_order.orders[0].target_pose.y],
                [pair_order.orders[1].target_pose.x, pair_order.orders[1].target_pose.y],
            ],
            dtype=float,
        )
        current_center = np.mean(self.hunter_positions, axis=0)
        desired_center = np.mean(desired, axis=0)
        current_line = _unit(self.hunter_positions[1] - self.hunter_positions[0])
        desired_line = _unit(desired[1] - desired[0])
        # A line has no intrinsic sign. If target assignment reverses the two
        # endpoints, choose the equivalent direction closest to the current
        # line instead of commanding an unnecessary 180-degree rotation.
        if float(np.dot(current_line, desired_line)) < 0.0:
            desired_line = -desired_line
        half_spacing = self.config.hunter_spacing_m / 2.0

        center_error = desired_center - current_center
        center_distance = float(np.linalg.norm(center_error))
        translation_velocity = (
            np.zeros(2)
            if center_distance < 1e-12
            else center_error / center_distance
            * min(self.config.hunter_speed_mps, center_distance / self.config.dt)
        )

        current_angle = _angle(current_line)
        desired_angle = _angle(desired_line)
        angle_error = _wrap_angle(desired_angle - current_angle)
        angular_limit = self.config.hunter_speed_mps / half_spacing
        angular_velocity = float(
            np.clip(angle_error / self.config.dt, -angular_limit, angular_limit)
        )

        normal = np.array([-current_line[1], current_line[0]])
        endpoint_v0 = translation_velocity - angular_velocity * half_spacing * normal
        endpoint_v1 = translation_velocity + angular_velocity * half_spacing * normal
        max_endpoint_speed = max(
            float(np.linalg.norm(endpoint_v0)), float(np.linalg.norm(endpoint_v1))
        )
        if max_endpoint_speed > self.config.hunter_speed_mps:
            scale = self.config.hunter_speed_mps / max_endpoint_speed
            translation_velocity *= scale
            angular_velocity *= scale

        new_center = current_center + translation_velocity * self.config.dt
        new_angle = current_angle + angular_velocity * self.config.dt
        new_line = np.array([math.cos(new_angle), math.sin(new_angle)])
        proposed = np.vstack(
            [
                new_center - half_spacing * new_line,
                new_center + half_spacing * new_line,
            ]
        )

        if all(
            self.map.is_free(
                Point2D(float(p[0]), float(p[1])),
                self.config.hunter_radius_m + 0.02,
            )
            for p in proposed
        ):
            self.hunter_positions = proposed

        spacing = float(np.linalg.norm(self.hunter_positions[1] - self.hunter_positions[0]))
        self.maximum_spacing_error_m = max(
            self.maximum_spacing_error_m,
            abs(spacing - self.config.hunter_spacing_m),
        )

        exit_vector = np.array(
            [
                self.supervisor.exit_position.x - self.animal_position[0],
                self.supervisor.exit_position.y - self.animal_position[1],
            ]
        )
        exit_direction = _unit(exit_vector)
        line = _unit(self.hunter_positions[1] - self.hunter_positions[0])
        normal_a = np.array([-line[1], line[0]])
        normal_b = -normal_a
        alignment = max(
            float(np.dot(normal_a, exit_direction)),
            float(np.dot(normal_b, exit_direction)),
        )
        self.minimum_normal_alignment = min(self.minimum_normal_alignment, alignment)

        for i in range(2):
            self.hunter_yaws[i] = math.atan2(
                self.animal_position[1] - self.hunter_positions[i, 1],
                self.animal_position[0] - self.hunter_positions[i, 0],
            )

    def _select_next_action(self) -> None:
        sample = float(self.rng.random())
        max_curvature = 1.0 / self.config.minimum_turn_radius_m
        if sample < self.config.probability_forward:
            self.current_action = "forward"
            self.current_speed = self.config.animal_forward_speed_mps
            self.current_curvature = 0.0
        elif sample < self.config.probability_forward + self.config.probability_left:
            self.current_action = "left"
            self.current_speed = self.config.animal_turn_speed_mps
            self.current_curvature = float(self.rng.uniform(0.0, max_curvature))
        else:
            self.current_action = "right"
            self.current_speed = self.config.animal_turn_speed_mps
            self.current_curvature = -float(self.rng.uniform(0.0, max_curvature))
        self.action_frames_remaining = self.config.action_hold_frames
        self.command_change_count += 1

    def _move_animal(self, siren_detected: bool = True) -> None:
        if self.action_frames_remaining <= 0:
            self.initial_segment_pending = False
            self._select_next_action()

        midpoint = np.mean(self.hunter_positions, axis=0)
        away = _unit(self.animal_position - midpoint)
        exit_direction = _unit(
            np.array(
                [
                    self.supervisor.exit_position.x - self.animal_position[0],
                    self.supervisor.exit_position.y - self.animal_position[1],
                ]
            )
        )
        desired = (
            _unit(
                self.config.siren_exit_bias * exit_direction
                + self.config.siren_away_bias * away
            )
            if siren_detected
            else self.animal_heading.copy()
        )

        # Steer away from occupied map boundaries while respecting curvature limits.
        clearance = self.map.clearance_m(
            Point2D(float(self.animal_position[0]), float(self.animal_position[1]))
        )
        distance_to_exit = float(
            np.linalg.norm(
                self.animal_position
                - np.array(
                    [self.supervisor.exit_position.x, self.supervisor.exit_position.y]
                )
            )
        )
        if (
            clearance < self.config.animal_clearance_steer_distance_m
            and distance_to_exit > self.config.exit_success_radius_m + 0.15
        ):
            gradient = self.map.clearance_gradient(
                Point2D(float(self.animal_position[0]), float(self.animal_position[1]))
            )
            weight = np.clip(
                (self.config.animal_clearance_steer_distance_m - clearance)
                / self.config.animal_clearance_steer_distance_m,
                0.0,
                1.0,
            )
            desired = _unit(desired + 1.8 * weight * gradient)

        heading_angle = _angle(self.animal_heading)
        heading_error = _wrap_angle(_angle(desired) - heading_angle)
        speed = max(self.current_speed, 1e-9)
        max_curvature = 1.0 / self.config.minimum_turn_radius_m
        steering_curvature = float(
            np.clip(
                heading_error / self.config.steering_time_constant_s / speed,
                -max_curvature,
                max_curvature,
            )
        )

        if self.current_action == "left":
            curvature = float(
                np.clip(
                    self.current_curvature
                    + self.config.side_steering_correction_gain * steering_curvature,
                    0.0,
                    max_curvature,
                )
            )
        elif self.current_action == "right":
            curvature = float(
                np.clip(
                    self.current_curvature
                    + self.config.side_steering_correction_gain * steering_curvature,
                    -max_curvature,
                    0.0,
                )
            )
        elif self.current_action == "initial_straight":
            curvature = 0.0
        else:
            curvature = steering_curvature

        new_heading_angle = heading_angle + speed * curvature * self.config.dt
        new_heading = np.array([math.cos(new_heading_angle), math.sin(new_heading_angle)])
        previous = self.animal_position.copy()
        candidate = previous + new_heading * speed * self.config.dt
        candidate_point = Point2D(float(candidate[0]), float(candidate[1]))

        if self.map.is_free(candidate_point, self.config.animal_radius_m):
            self.animal_position = candidate
        else:
            self.wall_blocked_frames += 1
            # Do not teleport or reflect: retain curvature-constrained heading and wait.

        actual_step = float(np.linalg.norm(self.animal_position - previous))
        self.animal_path_length_m += actual_step
        self.animal_heading = new_heading
        self.action_frames_remaining -= 1

        if abs(curvature) > 1e-12:
            self.minimum_turn_radius_observed_m = min(
                self.minimum_turn_radius_observed_m,
                1.0 / abs(curvature),
            )

        if self.initial_drive_position is not None and self.initial_drive_heading is not None:
            displacement = self.animal_position - self.initial_drive_position
            lateral = np.array(
                [-self.initial_drive_heading[1], self.initial_drive_heading[0]]
            )
            cross_track = abs(float(np.dot(displacement, lateral)))
            self.animal_cross_track_max_m = max(
                self.animal_cross_track_max_m, cross_track
            )

    def _success(self) -> bool:
        half = self.config.exit_success_size_m / 2.0
        exit_x = self.supervisor.exit_position.x
        exit_y = self.supervisor.exit_position.y
        return bool(
            exit_x - half <= self.animal_position[0] <= exit_x + half
            and exit_y <= self.animal_position[1] <= exit_y + self.config.exit_success_size_m
        )

    def reset_rl(self) -> np.ndarray:
        '''Start an episode with the siren active and return a noisy observation.'''
        self.phase = 'active'
        self.measurements.clear()
        self.filtered_animal = self.animal_position.copy()
        midpoint = np.mean(self.hunter_positions, axis=0)
        away = _unit(self.animal_position - midpoint)
        if float(np.linalg.norm(away)) < 1e-12:
            away = np.array([0.0, -1.0], dtype=float)
        angle = _angle(away) + math.radians(self._sample_truncated_gaussian_deg())
        self.animal_heading = np.array([math.cos(angle), math.sin(angle)], dtype=float)
        self.initial_drive_position = self.animal_position.copy()
        self.initial_drive_heading = self.animal_heading.copy()
        self.current_action = 'initial_straight'
        self.current_speed = self.config.animal_forward_speed_mps
        self.current_curvature = 0.0
        self.action_frames_remaining = self.config.action_hold_frames
        self.drive_time_s = 0.0
        return self._observe_animal(stationary=False).copy()

    def _siren_detected(self) -> bool:
        surface_distances = (
            np.linalg.norm(self.hunter_positions - self.animal_position[None, :], axis=1)
            - self.config.hunter_radius_m
        )
        return bool(np.any(surface_distances <= self.config.animal_visual_range_from_surface_m))

    def _move_hunters_rl(self, action: np.ndarray) -> tuple[int, int]:
        '''Apply physical [v1, w1, v2, w2] commands with collision rejection.'''
        command = np.asarray(action, dtype=float).reshape(4)
        linear = np.clip(command[[0, 2]], 0.0, self.config.hunter_speed_mps)
        angular = np.clip(
            command[[1, 3]],
            -self.config.hunter_angular_speed_radps,
            self.config.hunter_angular_speed_radps,
        )
        proposed_yaws = np.array([
            _wrap_angle(yaw + omega * self.config.dt)
            for yaw, omega in zip(self.hunter_yaws, angular)
        ])
        directions = np.column_stack((np.cos(proposed_yaws), np.sin(proposed_yaws)))
        proposed = self.hunter_positions + directions * linear[:, None] * self.config.dt

        wall_attempts = 0
        valid = np.ones(2, dtype=bool)
        for hunter_id, position in enumerate(proposed):
            point = Point2D(float(position[0]), float(position[1]))
            if not self.map.is_free(point, self.config.hunter_radius_m):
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

    def step_rl(self, action: np.ndarray) -> dict[str, object]:
        '''Advance one 30 Hz RL step and expose truth metrics plus noisy observation.'''
        exit_xy = np.array([self.supervisor.exit_position.x, self.supervisor.exit_position.y])
        previous_distance = float(np.linalg.norm(self.animal_position - exit_xy))
        previous_wall_frames = self.wall_blocked_frames
        wall_attempts, collision_attempts = self._move_hunters_rl(action)
        siren_detected = self._siren_detected()
        self._move_animal(siren_detected=siren_detected)
        measured = self._observe_animal(stationary=False).copy()
        current_distance = float(np.linalg.norm(self.animal_position - exit_xy))
        self.drive_time_s = self.rl_step_count * self.config.dt
        return {
            'measured_animal': measured,
            'distance_progress_m': previous_distance - current_distance,
            'success': self._success(),
            'timeout': self.drive_time_s >= self.config.max_drive_time_s,
            'siren_detected': siren_detected,
            'hunter_wall_collision_attempts': wall_attempts,
            'hunter_collision_attempts': collision_attempts,
            'animal_wall_blocked': self.wall_blocked_frames > previous_wall_frames,
            'spacing_m': float(np.linalg.norm(self.hunter_positions[1] - self.hunter_positions[0])),
        }

    def _record_history(self, elapsed_s: float, measured: np.ndarray) -> None:
        if not self.save_history:
            return
        self.history.append(
            {
                "time": elapsed_s,
                "phase": self.phase,
                "animal": self.animal_position.copy(),
                "measured": measured.copy(),
                "hunters": self.hunter_positions.copy(),
                "action": self.current_action,
            }
        )

    def run(self) -> dict[str, object]:
        cfg = self.config
        max_total = (
            cfg.observation_settle_time_s
            + cfg.max_formation_time_s
            + cfg.max_drive_time_s
        )
        steps = int(math.ceil(max_total / cfg.dt))
        success = False
        formation_failed = False
        timeout = False
        total_time_s = max_total
        drive_start_s = math.nan

        for step_index in range(steps):
            elapsed = step_index * cfg.dt
            measured = self._observe_animal(stationary=self.phase != "active")

            if self.phase == "observe":
                if elapsed >= cfg.observation_settle_time_s:
                    self._prepare_formation()

            elif self.phase == "formation":
                self._move_one_hunter_on_path()
                if self._formation_ready():
                    self.formation_dwell_s += cfg.dt
                else:
                    self.formation_dwell_s = 0.0

                if self.formation_dwell_s >= cfg.formation_dwell_time_s:
                    self._start_siren(elapsed)
                    drive_start_s = elapsed
                elif elapsed - cfg.observation_settle_time_s >= cfg.max_formation_time_s:
                    formation_failed = True
                    total_time_s = elapsed
                    self._record_history(elapsed, measured)
                    break

            else:
                self._move_hunters_rigid()
                self._move_animal()
                if self._success():
                    success = True
                    total_time_s = elapsed
                    self.drive_time_s = elapsed - drive_start_s
                    self._record_history(elapsed, measured)
                    break
                if elapsed - drive_start_s >= cfg.max_drive_time_s:
                    timeout = True
                    total_time_s = elapsed
                    self.drive_time_s = elapsed - drive_start_s
                    self._record_history(elapsed, measured)
                    break

            self._record_history(elapsed, measured)

        if self.phase == "active" and not math.isfinite(self.drive_time_s):
            self.drive_time_s = total_time_s - drive_start_s

        initial_to_exit = float(
            np.linalg.norm(
                self.initial_state.animal_position
                - np.array(
                    [self.supervisor.exit_position.x, self.supervisor.exit_position.y]
                )
            )
        )
        final_to_exit = float(
            np.linalg.norm(
                self.animal_position
                - np.array(
                    [self.supervisor.exit_position.x, self.supervisor.exit_position.y]
                )
            )
        )
        net_displacement = float(
            np.linalg.norm(self.animal_position - self.initial_state.animal_position)
        )
        effective_drive_time = max(self.drive_time_s, 1e-9)
        progress = max(0.0, initial_to_exit - final_to_exit)

        return {
            "success": success,
            "formation_failed": formation_failed,
            "timeout": timeout,
            "formation_time_s": self.formation_time_s,
            "drive_time_s": self.drive_time_s,
            "total_time_s": total_time_s,
            "initial_heading_offset_deg": self.initial_heading_offset_deg,
            "animal_path_length_m": self.animal_path_length_m,
            "animal_average_path_speed_mps": self.animal_path_length_m / effective_drive_time,
            "animal_net_speed_mps": net_displacement / effective_drive_time,
            "animal_exit_progress_speed_mps": progress / effective_drive_time,
            "animal_path_efficiency": net_displacement / max(self.animal_path_length_m, 1e-9),
            "animal_max_cross_track_m": self.animal_cross_track_max_m,
            "minimum_observed_turn_radius_m": self.minimum_turn_radius_observed_m,
            "wall_blocked_frames": self.wall_blocked_frames,
            "maximum_spacing_error_m": self.maximum_spacing_error_m,
            "minimum_normal_alignment": self.minimum_normal_alignment,
            "control_path_failures": self.control_path_failures,
            "quiet_visual_violation_frames": self.quiet_visual_violation_frames,
            "measurement_error_mean_m": self.measurement_error_sum / max(1, self.measurement_count),
            "measurement_error_max_m": self.measurement_error_max,
            "initial_animal_x": float(self.initial_state.animal_position[0]),
            "initial_animal_y": float(self.initial_state.animal_position[1]),
            "final_animal_x": float(self.animal_position[0]),
            "final_animal_y": float(self.animal_position[1]),
            "command_change_count": self.command_change_count,
        }


def generate_initial_state(
    occupancy_map: OccupancyMap,
    supervisor: HerdingSupervisor,
    spawn_center: np.ndarray,
    rng: np.random.Generator,
    config: SimulationConfig,
) -> InitialState:
    clearance = config.hunter_spawn_clearance_m
    hunter_positions = np.array(
        [[clearance, 1.8], [occupancy_map.width_m - clearance, 1.8]],
        dtype=float,
    )

    for _ in range(2000):
        radius = config.animal_spawn_radius_m * math.sqrt(float(rng.random()))
        angle = 2.0 * math.pi * float(rng.random())
        offset = radius * np.array([math.cos(angle), math.sin(angle)], dtype=float)
        animal = spawn_center + offset
        point = Point2D(float(animal[0]), float(animal[1]))
        if not occupancy_map.is_free(point, config.animal_radius_m):
            continue
        half_exit = config.exit_success_size_m / 2.0
        inside_exit_square = (
            supervisor.exit_position.x - half_exit <= animal[0]
            <= supervisor.exit_position.x + half_exit
            and supervisor.exit_position.y <= animal[1]
            <= supervisor.exit_position.y + config.exit_success_size_m
        )
        if inside_exit_square:
            continue
        if np.min(np.linalg.norm(hunter_positions - animal[None, :], axis=1)) < 0.8:
            continue
        return InitialState(animal_position=animal, hunter_positions=hunter_positions.copy())

    raise RuntimeError("Failed to generate a valid initial state")
