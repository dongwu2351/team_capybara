from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class Point2D:
    x: float
    y: float


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float = 0.0


@dataclass
class HunterOrder:
    hunter_id: int
    target_pose: Pose2D
    next_waypoint: Point2D
    path: list[Point2D] = field(default_factory=list)
    phase: str = "formation"
    exit_position: Point2D = field(default_factory=lambda: Point2D(0.0, 0.0))
    partner_target: Point2D | None = None
    expected_spacing_m: float = 1.2
    path_found: bool = True
    note: str = ""


@dataclass
class PairOrder:
    orders: tuple[HunterOrder, HunterOrder]
    formation_center: Point2D
    formation_normal_yaw: float
    spacing_m: float
    phase: str

    def for_hunter(self, hunter_id: int) -> HunterOrder:
        if hunter_id not in (0, 1):
            raise ValueError("hunter_id must be 0 or 1")
        return self.orders[hunter_id]
