from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
import math

import cv2
import numpy as np

from .types import Point2D


@dataclass(frozen=True)
class MapMetadata:
    resolution: float
    origin_x: float = 0.0
    origin_y: float = 0.0


class OccupancyMap:
    """ROS-style PGM occupancy map with bottom-left world origin."""

    def __init__(
        self,
        image: np.ndarray,
        metadata: MapMetadata,
        free_threshold: int = 250,
    ) -> None:
        if image.ndim != 2:
            raise ValueError("PGM image must be grayscale")
        self.image = image.astype(np.uint8, copy=True)
        self.metadata = metadata
        self.free_threshold = int(free_threshold)
        self.free_mask = self.image >= self.free_threshold
        self.height_px, self.width_px = self.image.shape
        self.width_m = self.width_px * self.metadata.resolution
        self.height_m = self.height_px * self.metadata.resolution

        # Distance to the nearest obstacle in pixels. Used for inflation and wall steering.
        self._distance_px = cv2.distanceTransform(
            self.free_mask.astype(np.uint8),
            cv2.DIST_L2,
            5,
        )

    @classmethod
    def from_pgm(
        cls,
        pgm_path: str | Path,
        resolution: float = 0.05,
        free_threshold: int = 250,
    ) -> "OccupancyMap":
        path = Path(pgm_path)
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None and path.exists():
            encoded = np.fromfile(str(path), dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Could not load PGM map: {path}")
        return cls(
            image=image,
            metadata=MapMetadata(resolution=resolution),
            free_threshold=free_threshold,
        )

    @staticmethod
    def prepare_horizontal_map(
        source_pgm: str | Path,
        output_pgm: str | Path,
        width_m: float = 5.6,
        height_m: float = 2.1,
        resolution: float = 0.05,
        exit_center_x_m: float | None = None,
        exit_width_m: float = 0.8,
        exit_side: str = "bottom",
        simplify_rectangular_room: bool = False,
    ) -> Path:
        """
        Rotate a portrait PGM to landscape, resize to the requested metric size,
        binarize it, and carve one centered exit in a long wall.
        """
        source = Path(source_pgm)
        output = Path(output_pgm)
        image = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Could not load source PGM: {source}")

        if image.shape[0] > image.shape[1]:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

        width_px = int(round(width_m / resolution))
        height_px = int(round(height_m / resolution))
        image = cv2.resize(
            image,
            (width_px, height_px),
            interpolation=cv2.INTER_NEAREST,
        )

        # Preserve only confidently free pixels; unknown/gray becomes occupied.
        binary = np.where(image >= 250, 254, 0).astype(np.uint8)

        if simplify_rectangular_room:
            # The supplied map is a single empty rectangular room. The raw PGM
            # contains a thick hand-drawn outer wall, so normalize it to a
            # one-pixel wall while preserving the metric room dimensions.
            binary[:, :] = 254
            binary[0, :] = 0
            binary[-1, :] = 0
            binary[:, 0] = 0
            binary[:, -1] = 0

        exit_center_x_m = (
            width_m / 2.0 if exit_center_x_m is None else exit_center_x_m
        )
        center_col = int(round(exit_center_x_m / resolution))
        half_width_px = max(1, int(round(exit_width_m / (2.0 * resolution))))
        c0 = max(1, center_col - half_width_px)
        c1 = min(width_px - 1, center_col + half_width_px + 1)
        carve_depth_px = max(2, int(round(0.15 / resolution)))

        if exit_side == "bottom":
            binary[height_px - carve_depth_px : height_px, c0:c1] = 254
        elif exit_side == "top":
            binary[0:carve_depth_px, c0:c1] = 254
        else:
            raise ValueError("exit_side must be 'bottom' or 'top'")

        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), binary):
            raise OSError(f"Failed to write processed PGM: {output}")
        return output

    def world_to_grid(self, point: Point2D) -> tuple[int, int]:
        col = int(math.floor((point.x - self.metadata.origin_x) / self.metadata.resolution))
        world_row = int(math.floor((point.y - self.metadata.origin_y) / self.metadata.resolution))
        row = self.height_px - 1 - world_row
        return row, col

    def grid_to_world(self, row: int, col: int) -> Point2D:
        x = self.metadata.origin_x + (col + 0.5) * self.metadata.resolution
        world_row = self.height_px - 1 - row
        y = self.metadata.origin_y + (world_row + 0.5) * self.metadata.resolution
        return Point2D(x=x, y=y)

    def in_bounds_grid(self, row: int, col: int) -> bool:
        return 0 <= row < self.height_px and 0 <= col < self.width_px

    @lru_cache(maxsize=32)
    def inflated_free_mask(self, radius_m_rounded: float) -> np.ndarray:
        radius_px = max(0.0, radius_m_rounded / self.metadata.resolution)
        return self.free_mask & (self._distance_px >= radius_px)

    def _inflated_mask(self, radius_m: float) -> np.ndarray:
        return self.inflated_free_mask(round(float(radius_m), 3))

    def is_free(self, point: Point2D, radius_m: float = 0.0) -> bool:
        row, col = self.world_to_grid(point)
        if not self.in_bounds_grid(row, col):
            return False
        return bool(self._inflated_mask(radius_m)[row, col])

    def nearest_free(self, point: Point2D, radius_m: float = 0.0) -> Point2D:
        mask = self._inflated_mask(radius_m)
        row, col = self.world_to_grid(point)
        row = min(max(row, 0), self.height_px - 1)
        col = min(max(col, 0), self.width_px - 1)
        if mask[row, col]:
            return self.grid_to_world(row, col)

        free_cells = np.argwhere(mask)
        if free_cells.size == 0:
            raise RuntimeError("No free cell exists after map inflation")
        delta = free_cells - np.array([row, col])
        index = int(np.argmin(np.sum(delta * delta, axis=1)))
        nearest_row, nearest_col = map(int, free_cells[index])
        return self.grid_to_world(nearest_row, nearest_col)

    def clearance_m(self, point: Point2D) -> float:
        row, col = self.world_to_grid(point)
        if not self.in_bounds_grid(row, col):
            return 0.0
        return float(self._distance_px[row, col] * self.metadata.resolution)

    def clearance_gradient(self, point: Point2D) -> np.ndarray:
        """Approximate world-space direction toward increasing obstacle clearance."""
        row, col = self.world_to_grid(point)
        if not self.in_bounds_grid(row, col):
            return np.zeros(2, dtype=float)
        r0 = max(0, row - 1)
        r1 = min(self.height_px - 1, row + 1)
        c0 = max(0, col - 1)
        c1 = min(self.width_px - 1, col + 1)
        d_dx = float(self._distance_px[row, c1] - self._distance_px[row, c0])
        # Image row increases downward, world y increases upward.
        d_dy = float(self._distance_px[r1, col] - self._distance_px[r0, col]) * -1.0
        vector = np.array([d_dx, d_dy], dtype=float)
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 1e-12 else vector

    def save_preview(self, output_png: str | Path) -> Path:
        path = Path(output_png)
        path.parent.mkdir(parents=True, exist_ok=True)
        preview = cv2.cvtColor(self.image, cv2.COLOR_GRAY2BGR)
        if not cv2.imwrite(str(path), preview):
            raise OSError(f"Failed to save map preview: {path}")
        return path
