from __future__ import annotations

from pathlib import Path
import torch
from torch import nn


class HerdingMLPPolicy(nn.Module):
    def __init__(self, observation_dim: int) -> None:
        super().__init__()
        self.observation_dim = observation_dim
        self.network = nn.Sequential(
            nn.Linear(observation_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 3), nn.Tanh(),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.network(observation)


def load_policy(path: Path, device: str | torch.device = "cpu") -> HerdingMLPPolicy:
    checkpoint = torch.load(path, map_location=device)
    model = HerdingMLPPolicy(int(checkpoint["observation_dim"]))
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()
