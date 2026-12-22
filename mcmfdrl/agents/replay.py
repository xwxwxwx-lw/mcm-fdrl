"""Experience replay buffer (paper: capacity 100000, batch size 32)."""

from __future__ import annotations

import numpy as np

__all__ = ["ReplayBuffer"]


class ReplayBuffer:
    """Fixed-capacity ring buffer of ``(s, a, r, s', legal', done)`` transitions.

    ``legal'`` is stored alongside the next state so the bootstrap target can
    mask out illegal adjustments instead of over-estimating their value.
    """

    def __init__(
        self,
        capacity: int,
        state_dim: int,
        action_dim: int,
        seed: int = 0,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_legal = np.zeros((capacity, action_dim), dtype=bool)
        self.dones = np.zeros(capacity, dtype=np.float32)

        self._size = 0
        self._cursor = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        next_legal: np.ndarray,
        done: bool = False,
    ) -> None:
        idx = self._cursor
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.next_legal[idx] = next_legal
        self.dones[idx] = float(done)

        self._cursor = (self._cursor + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        if self._size == 0:
            raise ValueError("cannot sample from an empty buffer")
        idx = self._rng.integers(0, self._size, size=batch_size)
        return {
            "states": self.states[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_states": self.next_states[idx],
            "next_legal": self.next_legal[idx],
            "dones": self.dones[idx],
        }
