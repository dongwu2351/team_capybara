from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Iterable

import numpy as np

from .map_model import OccupancyMap
from .types import Point2D


@dataclass(frozen=True)
class CircleKeepout:
    center: Point2D
    radius_m: float


def _apply_keepouts(
    occupancy_map: OccupancyMap,
    mask: np.ndarray,
    keepouts: Iterable[CircleKeepout],
) -> np.ndarray:
    result = mask.copy()
    for keepout in keepouts:
        center_row, center_col = occupancy_map.world_to_grid(keepout.center)
        radius_px = int(math.ceil(keepout.radius_m / occupancy_map.metadata.resolution))
        r0 = max(0, center_row - radius_px)
        r1 = min(occupancy_map.height_px, center_row + radius_px + 1)
        c0 = max(0, center_col - radius_px)
        c1 = min(occupancy_map.width_px, center_col + radius_px + 1)
        rows, cols = np.ogrid[r0:r1, c0:c1]
        distance_sq = (rows - center_row) ** 2 + (cols - center_col) ** 2
        result[r0:r1, c0:c1][distance_sq <= radius_px**2] = False
    return result


def astar_path(
    occupancy_map: OccupancyMap,
    start: Point2D,
    goal: Point2D,
    inflation_radius_m: float,
    keepouts: Iterable[CircleKeepout] = (),
) -> list[Point2D]:
    free = occupancy_map._inflated_mask(inflation_radius_m)
    free = _apply_keepouts(occupancy_map, free, keepouts)

    start = occupancy_map.nearest_free(start, inflation_radius_m)
    goal = occupancy_map.nearest_free(goal, inflation_radius_m)
    start_rc = occupancy_map.world_to_grid(start)
    goal_rc = occupancy_map.world_to_grid(goal)

    # Keepout may invalidate the nearest free point. Move to nearest available cell.
    def nearest_available(rc: tuple[int, int]) -> tuple[int, int]:
        if free[rc]:
            return rc
        cells = np.argwhere(free)
        if cells.size == 0:
            raise RuntimeError("No free cell available for A* planning")
        delta = cells - np.asarray(rc)
        idx = int(np.argmin(np.sum(delta * delta, axis=1)))
        return tuple(map(int, cells[idx]))

    start_rc = nearest_available(start_rc)
    goal_rc = nearest_available(goal_rc)

    neighbors = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    ]

    queue: list[tuple[float, tuple[int, int]]] = []
    heapq.heappush(queue, (0.0, start_rc))
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score = {start_rc: 0.0}

    def heuristic(rc: tuple[int, int]) -> float:
        return math.hypot(rc[0] - goal_rc[0], rc[1] - goal_rc[1])

    visited: set[tuple[int, int]] = set()

    while queue:
        _, current = heapq.heappop(queue)
        if current in visited:
            continue
        visited.add(current)
        if current == goal_rc:
            break

        for dr, dc, cost in neighbors:
            nxt = (current[0] + dr, current[1] + dc)
            if not occupancy_map.in_bounds_grid(*nxt) or not free[nxt]:
                continue
            tentative = g_score[current] + cost
            if tentative < g_score.get(nxt, math.inf):
                came_from[nxt] = current
                g_score[nxt] = tentative
                heapq.heappush(queue, (tentative + heuristic(nxt), nxt))

    if goal_rc != start_rc and goal_rc not in came_from:
        return []

    cells = [goal_rc]
    while cells[-1] != start_rc:
        cells.append(came_from[cells[-1]])
    cells.reverse()

    # Reduce redundant waypoints by retaining direction changes.
    reduced = [cells[0]]
    previous_direction: tuple[int, int] | None = None
    for index in range(1, len(cells)):
        direction = (
            cells[index][0] - cells[index - 1][0],
            cells[index][1] - cells[index - 1][1],
        )
        if previous_direction is not None and direction != previous_direction:
            reduced.append(cells[index - 1])
        previous_direction = direction
    if reduced[-1] != cells[-1]:
        reduced.append(cells[-1])

    return [occupancy_map.grid_to_world(row, col) for row, col in reduced]


def waypoint_at_lookahead(
    start: Point2D,
    path: list[Point2D],
    lookahead_m: float,
) -> Point2D:
    if not path:
        return start

    current = np.array([start.x, start.y], dtype=float)
    remaining = float(lookahead_m)

    for waypoint in path:
        target = np.array([waypoint.x, waypoint.y], dtype=float)
        segment = target - current
        length = float(np.linalg.norm(segment))
        if length < 1e-12:
            current = target
            continue
        if length >= remaining:
            position = current + segment / length * remaining
            return Point2D(float(position[0]), float(position[1]))
        remaining -= length
        current = target

    return path[-1]
