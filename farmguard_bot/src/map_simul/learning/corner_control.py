from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from herding_control import OccupancyMap, Point2D
from herding_control.planner import astar_path, waypoint_at_lookahead

from learning.config import LearningConfig


CORNER_NAMES = ("left_bottom", "right_bottom", "left_top", "right_top")


def corner_points(occupancy_map: OccupancyMap) -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0],
            [occupancy_map.width_m, 0.0],
            [0.0, occupancy_map.height_m],
            [occupancy_map.width_m, occupancy_map.height_m],
        ],
        dtype=float,
    )


def nearest_corner(
    occupancy_map: OccupancyMap, position: np.ndarray
) -> tuple[int, str, float]:
    distances = np.linalg.norm(corner_points(occupancy_map) - np.asarray(position), axis=1)
    index = int(np.argmin(distances))
    return index, CORNER_NAMES[index], float(distances[index])


def _point_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    segment = end - start
    denominator = float(np.dot(segment, segment))
    if denominator < 1e-12:
        return float(np.linalg.norm(point - start))
    ratio = float(np.clip(np.dot(point - start, segment) / denominator, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + ratio * segment)))


@dataclass
class CornerOpeningState:
    nearest_corner_id: int = -1
    nearest_corner_name: str | None = None
    nearest_corner_distance_m: float = math.inf
    corner_active: bool = False
    corner_latched: bool = False
    latched_corner_name: str | None = None
    detection_time_s: float | None = None
    opening_phase: bool = False
    opening_hunter_id: int | None = None
    opening_start_s: float = 0.0
    cooldown_until_s: float = 0.0
    opening_retry_count: int = 0
    opening_success: bool = False
    entry_exit_distance_m: float = math.inf
    opening_rotation_sign: float = 1.0
    path_found: bool = False


class CornerOpeningController:
    """Measured-position corner detector and priority rigid-pair opening controller."""

    def __init__(self, occupancy_map: OccupancyMap, config: LearningConfig) -> None:
        self.map = occupancy_map
        self.config = config
        # Route opening toward the center of the 0.8 x 0.8 success square,
        # rather than toward the bottom-wall anchor.
        self.exit_xy = np.array(
            [config.exit_x_m, config.exit_y_m + config.exit_size_m / 2.0],
            dtype=float,
        )
        self.state = CornerOpeningState()
        self.override_steps = 0
        self.opening_action_error_sum = 0.0
        self.opening_action_error_count = 0
        self.fallback_count = 0
        self._route_start = np.zeros(2, dtype=float)
        self._route_target = self.exit_xy.copy()

    def reset(self) -> None:
        self.state = CornerOpeningState()
        self.override_steps = 0
        self.opening_action_error_sum = 0.0
        self.opening_action_error_count = 0
        self.fallback_count = 0
        self._route_start = np.zeros(2, dtype=float)
        self._route_target = self.exit_xy.copy()

    def _route_segment(self, animal: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        start = Point2D(float(animal[0]), float(animal[1]))
        goal = Point2D(float(self.exit_xy[0]), float(self.exit_xy[1]))
        try:
            path = astar_path(self.map, start, goal, inflation_radius_m=0.0)
        except (RuntimeError, ValueError):
            path = []
        if path:
            target_point = waypoint_at_lookahead(start, path, lookahead_m=0.75)
            target = np.array([target_point.x, target_point.y], dtype=float)
            if float(np.linalg.norm(target - animal)) > 1e-9:
                return animal.copy(), target, True
        direction = self.exit_xy - animal
        norm = float(np.linalg.norm(direction))
        if norm < 1e-12:
            direction = np.array([0.0, -1.0], dtype=float)
        else:
            direction /= norm
        return animal.copy(), animal + 0.75 * direction, False

    def _candidate_targets(
        self, hunters: np.ndarray, opening_hunter: int, omega: float
    ) -> np.ndarray:
        line = hunters[1] - hunters[0]
        angle = math.atan2(float(line[1]), float(line[0])) + omega * self.config.dt
        direction = np.array([math.cos(angle), math.sin(angle)], dtype=float)
        half = self.config.hunter_spacing_m / 2.0
        anchor = hunters[1 - opening_hunter]
        center = anchor + (half * direction if opening_hunter == 1 else -half * direction)
        return np.vstack([center - half * direction, center + half * direction])

    def _candidate_score(self, targets: np.ndarray, opening_hunter: int) -> float:
        clearance = self.config.hunter_radius_m
        if not all(
            self.map.is_free(Point2D(float(p[0]), float(p[1])), clearance)
            for p in targets
        ):
            return -math.inf
        opened = targets[opening_hunter]
        route_distance = _point_segment_distance(
            opened, self._route_start, self._route_target
        )
        wall_clearance = self.map.clearance_m(Point2D(float(opened[0]), float(opened[1])))
        return route_distance + 0.20 * wall_clearance

    def _start_opening(
        self, measured_animal: np.ndarray, hunter_positions: np.ndarray, elapsed_s: float
    ) -> None:
        state = self.state
        self._route_start, self._route_target, state.path_found = self._route_segment(
            measured_animal
        )
        distances = [
            _point_segment_distance(hunter, self._route_start, self._route_target)
            for hunter in hunter_positions
        ]
        state.opening_hunter_id = int(np.argmin(distances))
        angular_limit = min(
            self.config.max_formation_omega_radps,
            self.config.max_hunter_speed_mps / self.config.hunter_spacing_m,
        )
        plus = self._candidate_targets(hunter_positions, state.opening_hunter_id, angular_limit)
        minus = self._candidate_targets(hunter_positions, state.opening_hunter_id, -angular_limit)
        state.opening_rotation_sign = (
            1.0
            if self._candidate_score(plus, state.opening_hunter_id)
            >= self._candidate_score(minus, state.opening_hunter_id)
            else -1.0
        )
        state.opening_phase = True
        state.opening_start_s = elapsed_s

    def update(
        self,
        measured_animal: np.ndarray,
        hunter_positions: np.ndarray,
        elapsed_s: float,
    ) -> CornerOpeningState:
        state = self.state
        index, name, distance = nearest_corner(self.map, measured_animal)
        state.nearest_corner_id = index
        state.nearest_corner_name = name
        state.nearest_corner_distance_m = distance
        exit_distance = float(np.linalg.norm(np.asarray(measured_animal) - self.exit_xy))

        entered = (
            not state.corner_active
            and distance <= self.config.corner_enter_radius_m + 1e-9
        )
        if entered:
            state.corner_active = True
            if not state.corner_latched:
                state.corner_latched = True
                state.latched_corner_name = name
                state.detection_time_s = elapsed_s
            state.entry_exit_distance_m = exit_distance
            if elapsed_s >= state.cooldown_until_s:
                self._start_opening(measured_animal, hunter_positions, elapsed_s)

        if (
            state.corner_active
            and distance >= self.config.corner_release_radius_m - 1e-9
        ):
            state.corner_active = False

        progress_confirmed = (
            math.isfinite(state.entry_exit_distance_m)
            and state.entry_exit_distance_m - exit_distance >= self.config.opening_progress_m
        )
        if state.opening_phase and not state.corner_active and progress_confirmed:
            state.opening_phase = False
            state.opening_success = True

        if (
            state.opening_phase
            and elapsed_s - state.opening_start_s >= self.config.opening_duration_s
        ):
            state.opening_phase = False
            state.cooldown_until_s = elapsed_s + self.config.opening_cooldown_s

        if (
            state.corner_active
            and not state.opening_phase
            and elapsed_s >= state.cooldown_until_s
        ):
            state.opening_retry_count += 1
            self._start_opening(measured_animal, hunter_positions, elapsed_s)
        return state

    def _pivot_action(
        self, hunter_positions: np.ndarray, *, record: bool
    ) -> np.ndarray | None:
        state = self.state
        if not state.opening_phase or state.opening_hunter_id is None:
            return None
        angular_limit = min(
            self.config.max_formation_omega_radps,
            self.config.max_hunter_speed_mps / self.config.hunter_spacing_m,
        )
        omega = state.opening_rotation_sign * angular_limit
        targets = self._candidate_targets(hunter_positions, state.opening_hunter_id, omega)
        if not math.isfinite(self._candidate_score(targets, state.opening_hunter_id)):
            omega *= -1.0
            targets = self._candidate_targets(hunter_positions, state.opening_hunter_id, omega)
            if not math.isfinite(self._candidate_score(targets, state.opening_hunter_id)):
                if record:
                    self.fallback_count += 1
                return None
            state.opening_rotation_sign *= -1.0

        line = hunter_positions[1] - hunter_positions[0]
        norm = float(np.linalg.norm(line))
        if norm < 1e-12:
            return None
        direction = line / norm
        perpendicular = np.array([-direction[1], direction[0]], dtype=float)
        half = self.config.hunter_spacing_m / 2.0
        center_velocity = (
            half * omega * perpendicular
            if state.opening_hunter_id == 1
            else -half * omega * perpendicular
        )
        return np.array(
            [
                center_velocity[0] / self.config.max_hunter_speed_mps,
                center_velocity[1] / self.config.max_hunter_speed_mps,
                omega / self.config.max_formation_omega_radps,
            ],
            dtype=np.float32,
        )

    def priority_action(
        self,
        proposed_action: np.ndarray,
        hunter_positions: np.ndarray,
        *,
        record: bool = True,
    ) -> tuple[np.ndarray, bool]:
        proposed = np.asarray(proposed_action, dtype=np.float32).reshape(3)
        if not self.state.opening_phase:
            return proposed, False
        opening = self._pivot_action(hunter_positions, record=record)
        if opening is None:
            # The exception remains authoritative even if neither pivot direction
            # is safe. Holding the pair is safer than passing an unverified policy
            # action; the next retry replans the A* route after the cooldown.
            opening = np.zeros(3, dtype=np.float32)
        if record:
            self.override_steps += 1
        if record and np.isfinite(proposed).all():
            self.opening_action_error_sum += float(np.linalg.norm(proposed - opening))
            self.opening_action_error_count += 1
        return opening, True

    @property
    def opening_duration_s(self) -> float:
        return self.override_steps * self.config.dt

    @property
    def opening_action_error_mean(self) -> float:
        return self.opening_action_error_sum / max(1, self.opening_action_error_count)
