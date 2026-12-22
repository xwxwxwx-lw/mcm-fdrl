"""Federated aggregation (paper Sec. IV-B, Eq. 18).

``theta_g = (1/M) * sum_i theta_i`` -- uniform average over the vehicles' local
parameter dictionaries, then broadcast back.  Local replay buffers stay on the
vehicles: only model parameters travel, which is the paper's communication saving.
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from ..agents.dqn import DQNAgent
from ..config import get_in
from ..env.scenario import Scenario
from .local import TrainingObserver, train

__all__ = ["fedavg", "make_federator", "train_federated"]


def fedavg(agents: list[DQNAgent]) -> dict[str, torch.Tensor]:
    """Average every parameter tensor across agents and return the global model."""
    if not agents:
        raise ValueError("fedavg needs at least one agent")

    reference = agents[0].get_parameters()
    averaged = {key: torch.zeros_like(value) for key, value in reference.items()}

    for agent in agents:
        params = agent.get_parameters()
        if params.keys() != reference.keys():
            raise ValueError("all agents must share the same network structure")
        for key, value in params.items():
            averaged[key] += value

    for key in averaged:
        averaged[key] /= len(agents)
    return averaged


def make_federator(agents: list[DQNAgent]) -> Callable[[], dict[str, torch.Tensor]]:
    """Return a zero-argument callable that aggregates and broadcasts parameters."""

    def federate() -> dict[str, torch.Tensor]:
        global_params = fedavg(agents)
        for agent in agents:
            agent.set_parameters(global_params)
        return global_params

    return federate


def train_federated(
    scenario: Scenario,
    config: dict[str, Any],
    episodes: int | None = None,
    seed: int = 0,
    device: str = "cpu",
    log_every: int = 50,
    eval_every: int = 100,
    verbose: bool = True,
    *,
    observer: TrainingObserver | None = None,
) -> dict[str, Any]:
    """Algorithm 3 with FedAvg every ``training.federation_every`` episodes."""
    federation_every = int(get_in(config, "training.federation_every", 10))
    if federation_every < 1:
        raise ValueError("training.federation_every must be >= 1 for federated training")

    from .local import build_agents  # local import keeps module deps one-directional

    agents = build_agents(scenario, config, device=device, seed=seed)
    federate = make_federator(agents)

    return train(
        scenario,
        config,
        episodes=episodes,
        seed=seed,
        device=device,
        log_every=log_every,
        eval_every=eval_every,
        verbose=verbose,
        agents=agents,
        federate_every=federation_every,
        aggregate=federate,
        observer=observer,
    )
