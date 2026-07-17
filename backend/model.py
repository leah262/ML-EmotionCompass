"""Compact MLP for observable affect classification."""

from __future__ import annotations

import torch
import torch.nn as nn

from config import FEATURE_DIM, NUM_CLASSES


class AffectClassifier(nn.Module):
    """Small regularized head sized for the low-dimensional feature space."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden1: int = 32,
        hidden2: int = 16,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.LayerNorm(hidden2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
