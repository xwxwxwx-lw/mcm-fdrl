"""Q-value network (paper Sec. IV-A): 18 -> 128 -> 128 -> 6, ReLU."""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["QNet"]


class QNet(nn.Module):
    """Fully connected Q-network with one input layer, two hidden layers, one output.

    Activations are ReLU, matching the paper.  The same architecture is used for
    every vehicle, which is what makes FedAvg aggregation possible later.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

        layers: list[nn.Module] = []
        prev = state_dim
        for width in hidden:
            layers.append(nn.Linear(prev, width))
            layers.append(nn.ReLU())
            prev = width
        layers.append(nn.Linear(prev, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
