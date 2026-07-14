from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json


OBSERVATION_FIELDS = (
    "animal_x", "animal_y", "animal_vx", "animal_vy",
    "hunter1_x", "hunter1_y", "hunter1_sin_yaw", "hunter1_cos_yaw",
    "hunter2_x", "hunter2_y", "hunter2_sin_yaw", "hunter2_cos_yaw",
    "hunter1_rel_x", "hunter1_rel_y", "hunter2_rel_x", "hunter2_rel_y",
    "exit_rel_x", "exit_rel_y", "formation_rel_x", "formation_rel_y",
    "spacing_error", "orientation_error", "midpoint_animal_distance",
    "animal_exit_distance", "hunter1_clearance", "hunter2_clearance",
    "animal_clearance", "hunter1_path_available", "hunter2_path_available",
    "formation_phase", "active_phase", "siren_on",
    "nearest_corner_distance", "corner_active", "opening_phase",
    "opening_hunter_id",
)


@dataclass(frozen=True)
class LearningConfig:
    map_width_m: float = 5.6
    map_height_m: float = 2.1
    resolution_m: float = 0.05
    exit_x_m: float = 2.8
    exit_y_m: float = 0.0
    exit_size_m: float = 0.8
    hunter_spacing_m: float = 1.2
    spacing_tolerance_m: float = 0.10
    spacing_accuracy_reward_per_second: float = 0.2
    hunter_radius_m: float = 0.2
    max_hunter_speed_mps: float = 0.3
    max_formation_omega_radps: float = 0.5
    update_hz: float = 30.0
    max_episode_time_s: float = 20.0
    corner_episode_time_s: float = 60.0
    corner_enter_radius_m: float = 0.70
    corner_release_radius_m: float = 0.85
    opening_duration_s: float = 4.0
    opening_cooldown_s: float = 1.0
    opening_progress_m: float = 0.05
    corner_time_reward_max: float = 100.0
    seed: int = 20260710

    @property
    def observation_dim(self) -> int:
        return len(OBSERVATION_FIELDS)

    @property
    def dt(self) -> float:
        return 1.0 / self.update_hz

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
