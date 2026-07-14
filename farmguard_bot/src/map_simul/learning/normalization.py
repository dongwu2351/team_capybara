from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np


@dataclass
class NormalizationStats:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "NormalizationStats":
        values = np.asarray(values, dtype=np.float32)
        return cls(values.mean(axis=0), np.maximum(values.std(axis=0), 1e-6))

    def normalize(self, values: np.ndarray) -> np.ndarray:
        result = (np.asarray(values, dtype=np.float32) - self.mean) / self.std
        return np.clip(result, -10.0, 10.0).astype(np.float32)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"mean": self.mean.tolist(), "std": self.std.tolist()}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "NormalizationStats":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(np.asarray(data["mean"], dtype=np.float32), np.asarray(data["std"], dtype=np.float32))
