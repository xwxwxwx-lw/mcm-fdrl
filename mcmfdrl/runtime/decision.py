"""Runtime decision making (paper Sec. IV-C, Algorithm 4).

At runtime the vehicle queries its Q-network for every adjustment operation, sets
illegal ones to ``-inf``, and stops as soon as the best valid Q-value drops below
``tau`` (0.03 in the paper) -- that is the "local plan found" signal.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..env.vec_env import VECEnv

__all__ = ["select_action", "run_runtime_loop"]


def select_action(q_values: np.ndarray, legal: np.ndarray, tau: float) -> int | None:
    """Algorithm 4, lines 11-24 for a single agent."""
    legal = np.asarray(legal, dtype=bool)
    if not legal.any():
        return None
    masked = np.where(legal, np.asarray(q_values, dtype=float), -np.inf)
    best = int(np.argmax(masked))
    if masked[best] < tau:
        return None
    return best


def run_runtime_loop(
    env: VECEnv,
    q_fn: Callable[[np.ndarray], np.ndarray],
    tau: float,
    max_iterations: int = 100,
    *,
    on_plan: Callable[[VECEnv, np.ndarray | None], None] | None = None,
) -> tuple[np.ndarray, float, int]:
    """Apply Algorithm 4 to every vehicle until no agent wants to move.

    ``q_fn`` maps the ``(M, state_dim)`` state matrix to an ``(M, action_dim)``
    Q-value matrix, so both per-agent models and one shared global model work.
    The optional read-only observer sees the reset plan (actions=None) and each
    completed joint step with its requested actions, including any skipped by step().
    Returns ``(final_plan, T, iterations_used)``.
    """
    env.reset()
    if on_plan is not None:
        on_plan(env, None)
    states = env.state()
    iterations = 0

    for it in range(max_iterations):
        q_matrix = np.asarray(q_fn(states))
        actions = np.full(env.m, -1)
        for i in range(env.m):
            action = select_action(q_matrix[i], env.legal_actions(i), tau)
            if action is not None:
                actions[i] = action
        if np.all(actions < 0):
            break
        states, _, _ = env.step(actions)
        iterations = it + 1
        if on_plan is not None:
            on_plan(env, actions)

    return env.plan.copy(), float(np.mean(env.t_i)), iterations
