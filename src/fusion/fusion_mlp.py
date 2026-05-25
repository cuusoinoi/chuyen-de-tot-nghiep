"""
Fusion MLP trên vector nối CodeBERT + graph (mặc định 896-d sau Z-score).

LAN1-style: input → hidden1 (512) → hidden2 (256) → num_classes (đọc từ metadata).
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn


class FusionMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 896,
        hidden1: int = 512,
        hidden2: int = 256,
        num_classes: int = 12,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.num_classes = num_classes
        self.dropout_p = dropout

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x):
        return self.net(x)

    def to_hparams(self) -> dict[str, Any]:
        return {
            "head": "mlp",
            "input_dim": self.input_dim,
            "hidden1": self.hidden1,
            "hidden2": self.hidden2,
            "num_classes": self.num_classes,
            "dropout": self.dropout_p,
        }

    @classmethod
    def from_hparams(cls, d: dict[str, Any]) -> "FusionMLP":
        return cls(
            input_dim=int(d.get("input_dim", 896)),
            hidden1=int(d.get("hidden1", 512)),
            hidden2=int(d.get("hidden2", 256)),
            num_classes=int(d.get("num_classes", d.get("n_classes", 12))),
            dropout=float(d.get("dropout", 0.3)),
        )
