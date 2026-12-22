"""Training loops (local and federated)."""

from .federated import fedavg, make_federator, train_federated
from .local import build_agents, train

__all__ = [
    "build_agents",
    "train",
    "fedavg",
    "make_federator",
    "train_federated",
]
