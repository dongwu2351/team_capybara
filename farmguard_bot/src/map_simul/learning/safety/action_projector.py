from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from herding_control import HerdingSupervisor, OccupancyMap, Point2D, Pose2D
from learning.config import LearningConfig


@dataclass
class ProjectionResult:
    projected_action: np.ndarray
    hunter1_target: np.ndarray
    hunter2_target: np.ndarray
    projection_applied: bool
    fallback_used: bool
    fallback_reason: str | None
    path_found: bool


class ActionProjector:
    def __init__(self, occupancy_map: OccupancyMap, supervisor: HerdingSupervisor, config: LearningConfig) -> None:
        self.map = occupancy_map
        self.supervisor = supervisor
        self.config = config

    def project(
        self, action: np.ndarray, hunter_positions: np.ndarray,
        hunter_yaws: np.ndarray, animal_position: np.ndarray,
    ) -> ProjectionResult:
        raw = np.asarray(action, dtype=float).reshape(3)
        reason: str | None = None
        if not np.isfinite(raw).all():
            reason = "non_finite_action"
        raw = np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=-1.0)
        clipped = np.clip(raw, -1.0, 1.0)
        projection_applied = not np.allclose(raw, clipped)
        velocity = clipped[:2] * self.config.max_hunter_speed_mps
        omega = float(clipped[2] * self.config.max_formation_omega_radps)
        half = self.config.hunter_spacing_m / 2.0
        endpoint_speed = float(np.linalg.norm(velocity)) + abs(omega) * half
        if endpoint_speed > self.config.max_hunter_speed_mps:
            scale = self.config.max_hunter_speed_mps / endpoint_speed
            velocity *= scale
            omega *= scale
            projection_applied = True
        center = hunter_positions.mean(axis=0) + velocity * self.config.dt
        line = hunter_positions[1] - hunter_positions[0]
        angle = math.atan2(line[1], line[0]) + omega * self.config.dt
        direction = np.array([math.cos(angle), math.sin(angle)])
        targets = np.vstack([center - half * direction, center + half * direction])
        clearance = self.config.hunter_radius_m
        for index in range(2):
            point = Point2D(float(targets[index, 0]), float(targets[index, 1]))
            if not self.map.is_free(point, clearance):
                nearest = self.map.nearest_free(point, clearance)
                targets[index] = [nearest.x, nearest.y]
                projection_applied = True
        # Rebuild an exact rigid pair around the projected midpoint.
        center = targets.mean(axis=0)
        targets = np.vstack([center - half * direction, center + half * direction])
        path_found = all(self.map.is_free(Point2D(float(p[0]), float(p[1])), clearance) for p in targets)
        fallback = reason is not None or not path_found
        if fallback:
            poses = tuple(Pose2D(float(p[0]), float(p[1]), float(y)) for p, y in zip(hunter_positions, hunter_yaws))
            order = self.supervisor.plan_pair_orders(
                poses, Point2D(float(animal_position[0]), float(animal_position[1])),
                phase="active", plan_paths=False,
            )
            targets = np.array([[o.target_pose.x, o.target_pose.y] for o in order.orders])
            reason = reason or "unsafe_projected_targets"
            path_found = all(o.path_found for o in order.orders)
        projected = np.array([
            velocity[0] / self.config.max_hunter_speed_mps,
            velocity[1] / self.config.max_hunter_speed_mps,
            omega / self.config.max_formation_omega_radps,
        ], dtype=np.float32)
        return ProjectionResult(projected, targets[0], targets[1], projection_applied, fallback, reason, path_found)
