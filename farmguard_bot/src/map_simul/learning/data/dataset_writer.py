from __future__ import annotations

from pathlib import Path
import json
import numpy as np


def write_episode(
    output_dir: Path, episode_id: int, observations: np.ndarray,
    actions: np.ndarray, phases: np.ndarray, success: bool,
    termination_reason: str, metadata: dict,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    observations = np.asarray(observations, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    if observations.ndim != 2 or actions.shape != (len(observations), 3):
        raise ValueError("Invalid observation/action shape")
    if not np.isfinite(observations).all() or not np.isfinite(actions).all():
        raise ValueError("Dataset contains NaN or inf")
    path = output_dir / f"episode_{episode_id:06d}.npz"
    np.savez_compressed(
        path, observations=observations, actions=actions,
        episode_id=np.int64(episode_id), timesteps=np.arange(len(observations)),
        phases=np.asarray(phases), success=np.bool_(success),
        termination_reason=np.asarray(termination_reason),
        metadata_json=np.asarray(json.dumps(metadata)),
    )
    return path


def write_metadata(output_dir: Path, metadata: dict) -> None:
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
