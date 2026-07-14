from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from herding_control import (
    ControllerConfig,
    HerdingSupervisor,
    OccupancyMap,
    Point2D,
    Pose2D,
)


@lru_cache(maxsize=8)
def _load_supervisor(
    pgm_path: str,
    resolution: float,
    exit_x: float,
    exit_y: float,
) -> HerdingSupervisor:
    occupancy_map = OccupancyMap.from_pgm(
        Path(pgm_path),
        resolution=resolution,
    )
    return HerdingSupervisor(
        occupancy_map,
        ControllerConfig(
            exit_x_m=exit_x,
            exit_y_m=exit_y,
            hunter_spacing_m=1.20,
            hunter_radius_m=0.20,
        ),
    )


def control_hunter(
    *,
    hunter_id: int,
    hunter_pose: tuple[float, float, float],
    partner_pose: tuple[float, float, float],
    animal_position: tuple[float, float],
    pgm_path: str,
    phase: str = "active",
    resolution: float = 0.05,
    exit_position: tuple[float, float] = (2.8, 0.0),
) -> dict[str, object]:
    """
    Per-hunter facade for the pair-level herding controller.

    Inputs
    ------
    hunter_id:
        0 for hunter 1, 1 for hunter 2.
    hunter_pose:
        (x, y, yaw) of the requested hunter in the map frame.
    partner_pose:
        (x, y, yaw) of the other hunter. This is required to keep target
        assignment and the 1.2m pair spacing consistent.
    animal_position:
        (x, y) in the map frame.
    pgm_path:
        Path to the processed horizontal PGM map.
    phase:
        "formation" while the animal is stationary, "active" after siren.

    Returns
    -------
    A dictionary ready to pass to a local motion/Nav2 layer.
    """
    if hunter_id not in (0, 1):
        raise ValueError("hunter_id must be 0 or 1")
    if phase not in ("formation", "active"):
        raise ValueError("phase must be 'formation' or 'active'")

    supervisor = _load_supervisor(
        str(Path(pgm_path).resolve()),
        float(resolution),
        float(exit_position[0]),
        float(exit_position[1]),
    )

    own = Pose2D(*map(float, hunter_pose))
    partner = Pose2D(*map(float, partner_pose))
    animal = Point2D(*map(float, animal_position))

    order = supervisor.plan_single_hunter_order(
        hunter_id=hunter_id,
        hunter_pose=own,
        partner_pose=partner,
        animal_position=animal,
        phase=phase,
    )

    return {
        "hunter_id": order.hunter_id,
        "phase": order.phase,
        "next_waypoint": {
            "x": order.next_waypoint.x,
            "y": order.next_waypoint.y,
        },
        "final_target": {
            "x": order.target_pose.x,
            "y": order.target_pose.y,
            "yaw": order.target_pose.yaw,
        },
        "partner_target": (
            None
            if order.partner_target is None
            else {
                "x": order.partner_target.x,
                "y": order.partner_target.y,
            }
        ),
        "expected_spacing_m": order.expected_spacing_m,
        "path_found": order.path_found,
        "path": [{"x": point.x, "y": point.y} for point in order.path],
        "note": order.note,
    }
