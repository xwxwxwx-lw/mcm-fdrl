"""Distributed local training (paper Sec. IV-B, Algorithm 3) without federation.

Each vehicle owns a DQN and a replay buffer; every environment step produces one
transition per vehicle, which is pushed and immediately used for one gradient
step.  Federation is layered on top of this in ``train/federated.py``.
"""

from __future__ import annotations

from typing import Any, Callable, Protocol

import numpy as np

from ..agents.dqn import DQNAgent
from ..config import get_in
from ..env.scenario import Scenario
from ..env.vec_env import VECEnv
from ..runtime.decision import run_runtime_loop

__all__ = ["TrainingObserver", "build_agents", "train"]


class TrainingObserver(Protocol):
    """Optional diagnostic hooks. A restart always begins at an episode boundary."""

    def on_start(self, agents: list[DQNAgent], order_rng: np.random.Generator) -> int:
        """Return the number of completed episodes after optional state restoration."""
        ...

    def on_step(
        self, env: VECEnv, states: np.ndarray, actions: np.ndarray,
        rewards: np.ndarray, previous_times: np.ndarray,
    ) -> None: ...

    def before_aggregate(self, episode: int) -> None: ...

    def after_episode(self, episode: int, t_train: float, loss: float | None) -> None: ...


def build_agents(
    scenario: Scenario,
    config: dict[str, Any],
    device: str = "cpu",
    seed: int = 0,
) -> list[DQNAgent]:
    """One agent per vehicle, all with the same network architecture."""
    return [
        DQNAgent(
            state_dim=5 * scenario.c + 3,
            action_dim=2 * scenario.c,
            config=config,
            device=device,
            seed=seed + i,
            init_seed=seed,  # every vehicle starts from the same global model
        )
        for i in range(scenario.m_vehicles)
    ]


def _policy(agents: list[DQNAgent]):
    def q_fn(states: np.ndarray) -> np.ndarray:
        return np.stack([agent.q_values(s) for agent, s in zip(agents, states)])

    return q_fn


def train(
    scenario: Scenario,
    config: dict[str, Any],
    episodes: int | None = None,
    seed: int = 0,
    device: str = "cpu",
    log_every: int = 50,
    eval_every: int = 100,
    verbose: bool = True,
    agents: list[DQNAgent] | None = None,
    federate_every: int = 0,
    aggregate: Callable[[], Any] | None = None,
    *,
    observer: TrainingObserver | None = None,
) -> dict[str, Any]:
    """Run Algorithm 3 (optionally federated) on one scenario and return history.

    ``agents`` lets the federated trainer inject agents it already holds;
    ``federate_every`` / ``aggregate`` enable periodic FedAvg without this module
    having to import the federated one (keeps the dependency direction one-way).
    A diagnostic observer can restore an episode boundary at startup. In that
    case ``episodes`` is the total budget and returned history covers the new
    episodes only. The observer maintains the full diagnostic history.
    """
    episodes = episodes or int(get_in(config, "training.episodes"))
    steps_per_episode = int(get_in(config, "training.steps_per_episode", 25))
    tau = float(get_in(config, "runtime.threshold_tau", 0.03))

    env = VECEnv(scenario, config)
    agents = agents if agents is not None else build_agents(
        scenario, config, device=device, seed=seed
    )
    order_rng = np.random.default_rng(seed + 99)

    history: dict[str, Any] = {
        "episode": [],
        "T_train": [],
        "T_eval": [],
        "eval_episode": [],
        "loss": [],
        "federated_episodes": [],
    }
    losses: list[float] = []

    completed = observer.on_start(agents, order_rng) if observer is not None else 0
    if observer is not None and not 0 <= completed <= episodes:
        raise ValueError("restored episode outside the training budget")
    for episode in range(completed + 1, episodes + 1):
        env.reset()
        episode_loss = 0.0
        n_loss = 0

        for step in range(steps_per_episode):
            states = env.state()
            actions = np.full(env.m, -1)
            for i in range(env.m):
                action = agents[i].select_action(states[i], env.legal_actions(i))
                if action is not None:
                    actions[i] = action

            order = order_rng.permutation(env.m).tolist()
            if observer is not None:
                previous_times = env.t_i.copy()
            next_states, rewards, _ = env.step(actions, order=order)
            if observer is not None:
                observer.on_step(env, states, actions, rewards, previous_times)

            # The step budget is the only terminal condition in the paper's
            # episodes.  Without this flag the bootstrap never stops and Q values
            # stay positive forever, so the tau-threshold at runtime never fires.
            is_last = step == steps_per_episode - 1

            for i in range(env.m):
                if actions[i] < 0:
                    continue
                agents[i].push(
                    states[i],
                    int(actions[i]),
                    float(rewards[i]),
                    next_states[i],
                    env.legal_actions(i),
                    done=is_last,
                )
                loss = agents[i].train_step()
                if loss is not None:
                    episode_loss += loss
                    n_loss += 1

        history["episode"].append(episode)
        history["T_train"].append(float(np.mean(env.t_i)))
        if n_loss:
            mean_loss = episode_loss / n_loss
            losses.append(mean_loss)
            history["loss"].append(mean_loss)

        if federate_every and aggregate is not None and episode % federate_every == 0:
            if observer is not None:
                observer.before_aggregate(episode)
            aggregate()
            history["federated_episodes"].append(episode)

        if eval_every and episode % eval_every == 0:
            env.reset()
            # the policy was trained with a 25-step horizon, so evaluate within it
            _, t_eval, iterations = run_runtime_loop(
                env, _policy(agents), tau, max_iterations=steps_per_episode
            )
            history["eval_episode"].append(episode)
            history["T_eval"].append(t_eval)
            if verbose:
                print(
                    f"episode {episode:5d} | T(train)={history['T_train'][-1]:7.4f} "
                    f"| T(eval)={t_eval:7.4f} | iters={iterations:3d} "
                    f"| loss={losses[-1] if losses else float('nan'):.4f}"
                )

        if observer is not None:
            observer.after_episode(
                episode, history["T_train"][-1], episode_loss / n_loss if n_loss else None
            )

    history["agents"] = agents
    history["env"] = env
    return history
