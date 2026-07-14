from __future__ import annotations

import torch
from torch import nn


class AnimalGRUPredictor(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 6))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(history)
        return self.head(output[:, -1])
