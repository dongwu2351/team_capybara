from __future__ import annotations

from pathlib import Path
import json
import numpy as np
from torch.utils.data import Dataset


def create_episode_split(dataset_dir: Path, output: Path, seed: int = 20260710) -> dict:
    files = sorted(dataset_dir.glob("episode_*.npz"))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(files))
    n_train, n_val = int(0.70 * len(files)), int(0.15 * len(files))
    split = {
        "seed": seed,
        "train": [files[i].name for i in order[:n_train]],
        "validation": [files[i].name for i in order[n_train:n_train + n_val]],
        "test": [files[i].name for i in order[n_train + n_val:]],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(split, indent=2), encoding="utf-8")
    return split


def load_frames(dataset_dir: Path, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    observations, actions = [], []
    for name in names:
        with np.load(dataset_dir / name, allow_pickle=False) as data:
            observations.append(data["observations"].astype(np.float32))
            actions.append(data["actions"].astype(np.float32))
    return np.concatenate(observations), np.concatenate(actions)


class FrameDataset(Dataset):
    def __init__(self, observations: np.ndarray, actions: np.ndarray) -> None:
        self.observations = observations.astype(np.float32)
        self.actions = actions.astype(np.float32)

    def __len__(self) -> int:
        return len(self.observations)

    def __getitem__(self, index: int):
        return self.observations[index], self.actions[index]
