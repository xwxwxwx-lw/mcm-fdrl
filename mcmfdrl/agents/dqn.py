"""DQN agent: local model, target network, replay buffer (paper Sec. IV-A/IV-B).

Hyperparameters come from ``config/default.yaml`` (``dqn:`` block): Huber delta 1,
gamma 0.99, Adam lr 5e-4, buffer 100k, batch 32, target sync every 200 steps.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..config import get_in
from ..models.qnet import QNet
from .replay import ReplayBuffer

__all__ = ["DQNAgent"]


class DQNAgent:
    """One vehicle's Q-learning agent (module 1 of MCM-FDRL)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: dict[str, Any],
        device: str = "cpu",
        seed: int = 0,
        init_seed: int | None = None,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = torch.device(device)

        hidden = tuple(get_in(config, "dqn.hidden", [128, 128]))
        self.gamma = float(get_in(config, "dqn.gamma", 0.99))
        self.batch_size = int(get_in(config, "dqn.batch_size", 32))
        self.huber_delta = float(get_in(config, "dqn.huber_delta", 1.0))
        self.target_sync_steps = int(get_in(config, "dqn.target_sync_steps", 200))
        self.lr = float(get_in(config, "dqn.lr", 5e-4))

        eps_cfg = get_in(config, "dqn.epsilon", {}) or {}
        self.eps_start = float(eps_cfg.get("start", 1.0))
        self.eps_end = float(eps_cfg.get("end", 0.05))
        self.eps_decay_steps = int(eps_cfg.get("decay_steps", 10000))

        # ``init_seed`` decouples weight initialisation from exploration: federated
        # agents must start from the *same* global model (otherwise they land in
        # different loss basins and FedAvg destroys what each of them learned),
        # while still exploring with independent random streams.
        torch.manual_seed(seed if init_seed is None else init_seed)
        self.online = QNet(state_dim, action_dim, hidden).to(self.device)
        self.target = QNet(state_dim, action_dim, hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.lr)
        self.buffer = ReplayBuffer(
            int(get_in(config, "dqn.replay_capacity", 100000)),
            state_dim,
            action_dim,
            seed=seed + 1,
        )

        self.steps = 0
        self._rng = np.random.default_rng(seed + 2)

    # ------------------------------------------------------------------ acting
    @property
    def epsilon(self) -> float:
        frac = min(1.0, self.steps / max(1, self.eps_decay_steps))
        return self.eps_start + (self.eps_end - self.eps_start) * frac

    @torch.no_grad()
    def q_values(self, state: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(np.asarray(state, dtype=np.float32), device=self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return self.online(x).cpu().numpy().reshape(-1)

    def select_action(
        self,
        state: np.ndarray,
        legal: np.ndarray,
        epsilon: float | None = None,
        tau: float | None = None,
    ) -> int | None:
        """Epsilon-greedy during training; Algorithm 4 (tau threshold) at runtime."""
        legal = np.asarray(legal, dtype=bool)
        if not legal.any():
            return None

        if tau is None:
            eps = self.epsilon if epsilon is None else epsilon
            if self._rng.random() < eps:
                return int(self._rng.choice(np.flatnonzero(legal)))

        masked = np.where(legal, self.q_values(state), -np.inf)
        best = int(np.argmax(masked))
        if tau is not None and masked[best] < tau:
            return None
        return best

    # ---------------------------------------------------------------- learning
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        next_legal: np.ndarray,
        done: bool = False,
    ) -> None:
        self.buffer.push(state, action, reward, next_state, next_legal, done)

    def train_step(self) -> float | None:
        """One gradient step on a mini-batch; returns the Huber loss."""
        if len(self.buffer) < self.batch_size:
            return None

        batch = self.buffer.sample(self.batch_size)
        states = torch.as_tensor(batch["states"], device=self.device)
        actions = torch.as_tensor(batch["actions"], device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(batch["rewards"], device=self.device)
        next_states = torch.as_tensor(batch["next_states"], device=self.device)
        next_legal = torch.as_tensor(batch["next_legal"], device=self.device)
        dones = torch.as_tensor(batch["dones"], device=self.device)

        q_sa = self.online(states).gather(1, actions).squeeze(1)

        with torch.no_grad():
            q_next = self.target(next_states).masked_fill(~next_legal, float("-inf"))
            best_next = q_next.max(dim=1).values
            # a state with no legal adjustment has zero continuation value
            best_next = torch.where(
                torch.isfinite(best_next), best_next, torch.zeros_like(best_next)
            )
            target = rewards + self.gamma * (1.0 - dones) * best_next

        loss = F.smooth_l1_loss(q_sa, target, beta=self.huber_delta)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.steps += 1
        if self.steps % self.target_sync_steps == 0:
            self.sync_target()
        return float(loss.item())

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    # --------------------------------------------------------------- federation
    def get_parameters(self) -> dict[str, torch.Tensor]:
        """Local model parameters for upload to the aggregation unit."""
        return {k: v.detach().clone() for k, v in self.online.state_dict().items()}

    def set_parameters(self, parameters: dict[str, torch.Tensor]) -> None:
        """Overwrite the local model with aggregated (global) parameters.

        The Adam moments are reset as well: after the parameters are replaced they
        describe a trajectory the local model no longer follows, and keeping them
        makes the next updates unstable (observed as a collapse right after
        aggregation).
        """
        self.online.load_state_dict(parameters)
        self.sync_target()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.lr)
