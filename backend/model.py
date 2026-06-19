"""PyTorch MLP for social-state classification."""

from __future__ import annotations

import torch
import torch.nn as nn

from config import FEATURE_DIM, NUM_CLASSES


class SocialUnderstandingModel(nn.Module):
    """MLP: feature_dim -> 32 -> 16 -> num_classes."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden1: int = 32,
        hidden2: int = 16,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
