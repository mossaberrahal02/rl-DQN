from __future__ import annotations

import torch
import torch.nn as nn
from typing import List


class QNetwork(nn.Module):
    """Fully-connected MLP that maps observations to Q-values for each action."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_sizes: List[int],
        activation: str = "relu",
    ) -> None:
        super().__init__()

        act_fn = {"relu": nn.ReLU, "tanh": nn.Tanh}[activation]

        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(act_fn())
            in_dim = h
        layers.append(nn.Linear(in_dim, n_actions))

        self.net = nn.Sequential(*layers)
        self._init_weights(activation)

    def _init_weights(self, activation: str) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if activation == "relu":
                    nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                else:
                    nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
