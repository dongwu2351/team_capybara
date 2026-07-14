from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .map_model import OccupancyMap
from .planner import CircleKeepout, astar_path, waypoint_at_lookahead
from .types import HunterOrder, PairOrder, Point2D, Pose2D


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else np.zeros_like(vector)


@dataclass
class ControllerConfig:
    hunter_spacing_m: float = 1.20
    hunter_radius_m: float = 0.20
    map_clearance_m: float = 0.02
    quiet_keepout_center_radius_m: float = 0.52
    initial_rear_distance_m: float = 0.64
    active_rear_distance_m: float = 0.35
    waypoint_lookahead_m: float = 0.25
    exit_x_m: float = 2.80
    exit_y_m: float = 0.00
    formation_position_tolerance_m: float = 0.08
    formation_spacing_tolerance_m: float = 0.08
    formation_normal_alignment_min: float = 0.97


class HerdingSupervisor:
    """
    Pair-level controller.

    Recommended API:
        plan_pair_orders([hunter1_pose, hunter2_pose], animal_position, phase)

    A single hunter order can be retrieved from the pair result with
    PairOrder.for_hunter(hunter_id). Pair-level input is required to guarantee
    target assignment and 1.2m spacing consistently.
    """

    def __init__(
        self,
        occupancy_map: OccupancyMap,
        config: ControllerConfig | None = None,
    ) -> None:
        self.map = occupancy_map
        self.config = config or ControllerConfig()
        self.exit_position = Point2D(
            self.config.exit_x_m,
            self.config.exit_y_m,
        )

    def _fit_pair_to_map(
        self,
        desired_center: np.ndarray,
        lateral: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        half = cfg.hunter_spacing_m / 2.0
        clearance = cfg.hunter_radius_m + cfg.map_clearance_m
        # Grid-cell distance transforms are conservative near the wall. Keep
        # an additional 1.5 pixels so the analytical target passes the map
        # inflation check without invoking the generic obstacle search.
        bound_clearance = (
            clearance + 1.5 * self.map.metadata.resolution
        )

        # Fast analytical projection for a rectangular room. This preserves
        # the exact 1.2m spacing and the requested line orientation.
        extent_x = abs(half * lateral[0])
        extent_y = abs(half * lateral[1])
        minimum_center = np.array(
            [bound_clearance + extent_x, bound_clearance + extent_y],
            dtype=float,
        )
        maximum_center = np.array(
            [
                self.map.width_m - bound_clearance - extent_x,
                self.map.height_m - bound_clearance - extent_y,
            ],
            dtype=float,
        )
        center = np.clip(desired_center, minimum_center, maximum_center)
        pair = np.vstack(
            [center - half * lateral, center + half * lateral]
        )
        points = [Point2D(float(p[0]), float(p[1])) for p in pair]
        if all(self.map.is_free(point, clearance) for point in points):
            return center, pair

        # Generic fallback for a PGM containing internal obstacles.
        candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
        radii = np.arange(0.0, 0.81, 0.05)
        angles = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)

        for radius in radii:
            offsets = [np.zeros(2)] if radius == 0.0 else [
                radius * np.array([math.cos(a), math.sin(a)]) for a in angles
            ]
            for offset in offsets:
                candidate_center = center + offset
                candidate_center = np.clip(
                    candidate_center, minimum_center, maximum_center
                )
                candidate_pair = np.vstack(
                    [
                        candidate_center - half * lateral,
                        candidate_center + half * lateral,
                    ]
                )
                candidate_points = [
                    Point2D(float(p[0]), float(p[1])) for p in candidate_pair
                ]
                if all(
                    self.map.is_free(point, clearance)
                    for point in candidate_points
                ):
                    candidates.append(
                        (
                            float(np.linalg.norm(candidate_center - desired_center)),
                            candidate_center,
                            candidate_pair,
                        )
                    )
            if candidates:
                break

        if not candidates:
            projected_points = [
                self.map.nearest_free(
                    Point2D(float(p[0]), float(p[1])),
                    clearance,
                )
                for p in pair
            ]
            projected = np.array(
                [[point.x, point.y] for point in projected_points],
                dtype=float,
            )
            return np.mean(projected, axis=0), projected

        _, best_center, best_pair = min(candidates, key=lambda item: item[0])
        return best_center, best_pair

    def formation_geometry(
        self,
        animal_position: Point2D,
        phase: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        animal = np.array([animal_position.x, animal_position.y], dtype=float)
        exit_xy = np.array([self.exit_position.x, self.exit_position.y], dtype=float)
        normal = _unit(exit_xy - animal)
        if float(np.linalg.norm(normal)) < 1e-12:
            normal = np.array([0.0, -1.0])
        lateral = np.array([-normal[1], normal[0]], dtype=float)
        rear = (
            self.config.initial_rear_distance_m
            if phase == "formation"
            else self.config.active_rear_distance_m
        )
        desired_center = animal - rear * normal
        center, pair = self._fit_pair_to_map(desired_center, lateral)
        return center, normal, pair

    @staticmethod
    def _assign_pair(
        hunter_poses: tuple[Pose2D, Pose2D],
        targets: np.ndarray,
    ) -> np.ndarray:
        current = np.array(
            [[hunter_poses[0].x, hunter_poses[0].y], [hunter_poses[1].x, hunter_poses[1].y]],
            dtype=float,
        )
        assignment_a = targets.copy()
        assignment_b = targets[::-1].copy()
        cost_a = float(np.linalg.norm(current - assignment_a, axis=1).sum())
        cost_b = float(np.linalg.norm(current - assignment_b, axis=1).sum())
        return assignment_a if cost_a <= cost_b else assignment_b

    def plan_pair_orders(
        self,
        hunter_poses: tuple[Pose2D, Pose2D] | list[Pose2D],
        animal_position: Point2D,
        phase: str = "formation",
        plan_paths: bool = True,
    ) -> PairOrder:
        if len(hunter_poses) != 2:
            raise ValueError("Exactly two hunter poses are required")
        hunter_tuple = (hunter_poses[0], hunter_poses[1])
        center, normal, pair = self.formation_geometry(animal_position, phase)
        assigned = self._assign_pair(hunter_tuple, pair)

        orders: list[HunterOrder] = []
        for hunter_id, (pose, target) in enumerate(zip(hunter_tuple, assigned)):
            start = Point2D(pose.x, pose.y)
            goal = Point2D(float(target[0]), float(target[1]))
            if plan_paths:
                keepouts = (
                    [CircleKeepout(animal_position, self.config.quiet_keepout_center_radius_m)]
                    if phase == "formation"
                    else []
                )
                path = astar_path(
                    occupancy_map=self.map,
                    start=start,
                    goal=goal,
                    inflation_radius_m=(
                        self.config.hunter_radius_m + self.config.map_clearance_m
                    ),
                    keepouts=keepouts,
                )
                next_waypoint = waypoint_at_lookahead(
                    start=start,
                    path=path,
                    lookahead_m=self.config.waypoint_lookahead_m,
                )
            else:
                path = [goal]
                next_waypoint = goal
            yaw = math.atan2(animal_position.y - goal.y, animal_position.x - goal.x)
            partner = assigned[1 - hunter_id]
            orders.append(
                HunterOrder(
                    hunter_id=hunter_id,
                    target_pose=Pose2D(goal.x, goal.y, yaw),
                    next_waypoint=next_waypoint,
                    path=path,
                    phase=phase,
                    exit_position=self.exit_position,
                    partner_target=Point2D(float(partner[0]), float(partner[1])),
                    expected_spacing_m=self.config.hunter_spacing_m,
                    path_found=bool(path),
                    note=(
                        "Send next_waypoint to the local navigation stack; "
                        "face the animal at target_pose.yaw."
                    ),
                )
            )

        normal_yaw = math.atan2(normal[1], normal[0])
        return PairOrder(
            orders=(orders[0], orders[1]),
            formation_center=Point2D(float(center[0]), float(center[1])),
            formation_normal_yaw=normal_yaw,
            spacing_m=self.config.hunter_spacing_m,
            phase=phase,
        )

    def plan_single_hunter_order(
        self,
        hunter_id: int,
        hunter_pose: Pose2D,
        animal_position: Point2D,
        partner_pose: Pose2D,
        phase: str = "formation",
    ) -> HunterOrder:
        """Thin wrapper matching a per-hunter control function interface."""
        poses = [hunter_pose, partner_pose] if hunter_id == 0 else [partner_pose, hunter_pose]
        pair_order = self.plan_pair_orders(poses, animal_position, phase)
        return pair_order.for_hunter(hunter_id)

    def formation_ready(
        self,
        hunter_poses: tuple[Pose2D, Pose2D] | list[Pose2D],
        animal_position: Point2D,
    ) -> bool:
        center, normal, _ = self.formation_geometry(animal_position, "formation")
        current = np.array(
            [[hunter_poses[0].x, hunter_poses[0].y], [hunter_poses[1].x, hunter_poses[1].y]],
            dtype=float,
        )
        midpoint = np.mean(current, axis=0)
        spacing = float(np.linalg.norm(current[1] - current[0]))
        line = _unit(current[1] - current[0])
        normal_a = np.array([-line[1], line[0]])
        normal_b = -normal_a
        alignment = max(float(np.dot(normal_a, normal)), float(np.dot(normal_b, normal)))
        return bool(
            float(np.linalg.norm(midpoint - center))
            <= self.config.formation_position_tolerance_m
            and abs(spacing - self.config.hunter_spacing_m)
            <= self.config.formation_spacing_tolerance_m
            and alignment >= self.config.formation_normal_alignment_min
        )
