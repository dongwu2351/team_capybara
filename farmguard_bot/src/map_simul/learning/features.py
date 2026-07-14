from __future__ import annotations

import math
import numpy as np

from herding_control import HerdingSupervisor, OccupancyMap, Point2D, Pose2D
from herding_control.types import PairOrder
from .config import LearningConfig
from .corner_control import nearest_corner


def wrap_angle(value: float) -> float:
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else np.zeros_like(vector)


def pair_order_to_expert_action(
    hunter_poses: tuple[Pose2D, Pose2D], pair_order: PairOrder, dt: float,
    hunter_spacing: float, max_hunter_speed: float,
    max_omega: float = 0.5,
) -> np.ndarray:
    current = np.array([[p.x, p.y] for p in hunter_poses], dtype=float)
    target = np.array([
        [pair_order.orders[0].target_pose.x, pair_order.orders[0].target_pose.y],
        [pair_order.orders[1].target_pose.x, pair_order.orders[1].target_pose.y],
    ])
    velocity = (target.mean(axis=0) - current.mean(axis=0)) / dt
    current_line = _unit(current[1] - current[0])
    target_line = _unit(target[1] - target[0])
    if float(np.dot(current_line, target_line)) < 0.0:
        target_line = -target_line
    omega = wrap_angle(math.atan2(target_line[1], target_line[0]) - math.atan2(current_line[1], current_line[0])) / dt
    omega = float(np.clip(omega, -max_omega, max_omega))
    half = hunter_spacing / 2.0
    endpoint_speed = float(np.linalg.norm(velocity)) + abs(omega) * half
    if endpoint_speed > max_hunter_speed:
        scale = max_hunter_speed / endpoint_speed
        velocity *= scale
        omega *= scale
    return np.array([
        np.clip(velocity[0] / max_hunter_speed, -1.0, 1.0),
        np.clip(velocity[1] / max_hunter_speed, -1.0, 1.0),
        np.clip(omega / max_omega, -1.0, 1.0),
    ], dtype=np.float32)


def build_observation(
    occupancy_map: OccupancyMap, supervisor: HerdingSupervisor,
    hunter_positions: np.ndarray, hunter_yaws: np.ndarray,
    animal_position: np.ndarray, animal_velocity: np.ndarray,
    phase: str, siren_on: bool, config: LearningConfig,
    *,
    nearest_corner_distance: float | None = None,
    corner_active: bool = False,
    opening_phase: bool = False,
    opening_hunter_id: int | None = None,
) -> np.ndarray:
    midpoint = hunter_positions.mean(axis=0)
    spacing = float(np.linalg.norm(hunter_positions[1] - hunter_positions[0]))
    line = _unit(hunter_positions[1] - hunter_positions[0])
    normal = np.array([-line[1], line[0]])
    exit_xy = np.array([config.exit_x_m, config.exit_y_m])
    exit_direction = _unit(exit_xy - animal_position)
    orientation_error = 1.0 - abs(float(np.dot(normal, exit_direction)))
    pair = tuple(Pose2D(float(p[0]), float(p[1]), float(y)) for p, y in zip(hunter_positions, hunter_yaws))
    animal_point = Point2D(float(animal_position[0]), float(animal_position[1]))
    orders = supervisor.plan_pair_orders(pair, animal_point, phase="active", plan_paths=False)
    formation_center = np.array([orders.formation_center.x, orders.formation_center.y])
    clearances = [occupancy_map.clearance_m(Point2D(float(p[0]), float(p[1]))) for p in hunter_positions]
    if nearest_corner_distance is None:
        _, _, nearest_corner_distance = nearest_corner(occupancy_map, animal_position)
    values = np.array([
        animal_position[0], animal_position[1], animal_velocity[0], animal_velocity[1],
        hunter_positions[0, 0], hunter_positions[0, 1], math.sin(hunter_yaws[0]), math.cos(hunter_yaws[0]),
        hunter_positions[1, 0], hunter_positions[1, 1], math.sin(hunter_yaws[1]), math.cos(hunter_yaws[1]),
        *(hunter_positions[0] - animal_position), *(hunter_positions[1] - animal_position),
        *(exit_xy - animal_position), *(formation_center - animal_position),
        spacing - config.hunter_spacing_m, orientation_error,
        np.linalg.norm(midpoint - animal_position), np.linalg.norm(exit_xy - animal_position),
        clearances[0], clearances[1], occupancy_map.clearance_m(animal_point),
        float(orders.orders[0].path_found), float(orders.orders[1].path_found),
        float(phase == "formation"), float(phase == "active"), float(siren_on),
        nearest_corner_distance, float(corner_active), float(opening_phase),
        -1.0 if opening_hunter_id is None else float(opening_hunter_id),
    ], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Observation contains NaN or inf")
    if values.shape != (config.observation_dim,):
        raise ValueError(f"Observation shape mismatch: {values.shape}")
    return values
