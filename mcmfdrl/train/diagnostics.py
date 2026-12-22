"""Read-only measurements for a paired comparison of local training and FedAvg."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from ..agents.dqn import DQNAgent
from ..env.scenario import Scenario
from ..env.vec_env import VECEnv
from ..runtime.decision import run_runtime_loop
from .federated import train_federated
from .local import _policy, build_agents, train
from .runtime_trace import RuntimeTrace

METHODS = ("local", "local_reset", "federated")


def runtime_diagnostics(
    scenario: Scenario, config: dict[str, Any], agents: list[DQNAgent], limit: int,
    *, trace_runtime: bool = False,
) -> dict[str, Any]:
    """Observe exactly one call to Algorithm 4, including its terminal decision."""
    env = VECEnv(scenario, config)
    policy = _policy(agents)
    tau = float(config["runtime"]["threshold_tau"])
    seen: dict[bytes, int] = {}
    repeats = 0
    first_repeat = period = None
    trace: list[list[float | None]] = []
    times: list[float] = []
    runtime = RuntimeTrace() if trace_runtime else None

    def record_plan(env: VECEnv, actions: np.ndarray | None) -> None:
        nonlocal repeats, first_repeat, period
        # Each move changes a component by theta. Quantise away round-off noise.
        key = np.rint(env.plan / env.theta[:, None]).astype(np.int64).tobytes()
        step = len(times)
        if key in seen:
            repeats += 1
            if first_repeat is None:
                first_repeat, period = step, step - seen[key]
        else:
            seen[key] = step
        times.append(float(env.t_i.mean()))
        if runtime is not None:
            runtime.record(env, actions, times[-1])

    def observe(states: np.ndarray) -> np.ndarray:
        q = policy(states)
        if not np.isfinite(q).all():
            raise FloatingPointError("non-finite runtime Q")
        maxima = []
        for i, row in enumerate(q):
            legal = env.legal_actions(i)
            maxima.append(float(row[legal].max()) if legal.any() else None)
        trace.append(maxima)
        return q

    _, t_eval, iterations = run_runtime_loop(
        env, observe, tau, max_iterations=limit, on_plan=record_plan,
    )
    if iterations == limit:
        stop = "max_iterations"
    elif all(value is None for value in trace[-1]):
        stop = "no_legal_actions"
    else:
        stop = "below_tau"
    legal_values = [
        value for decision in trace for value in decision if value is not None
    ]
    all_below = bool(legal_values and max(legal_values) < tau)
    all_no_legal = stop == "no_legal_actions"
    hit_limit = stop == "max_iterations"
    metrics = {
        "T_eval": t_eval, "iterations": iterations, "stop_reason": stop,
        "all_no_legal_actions": all_no_legal,
        "all_legal_q_below_tau": all_below,
        "reached_max_iterations": hit_limit,
        "no_legal_action_decisions": sum(v is None for row in trace for v in row),
        "below_tau_decisions": sum(
            v is not None and v < tau for row in trace for v in row
        ),
        "repeated_plan_count": repeats, "first_repeat_iteration": first_repeat,
        "first_repeat_period": period, "T_by_step": times, "max_legal_q": trace,
    }
    if runtime is not None:
        metrics["runtime_trace"] = runtime.report(env, times)
    return metrics


def fixed_probes(scenario: Scenario, config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Stack every vehicle's state and mask at 0, 6, 12 and 18 fixed add steps."""
    env = VECEnv(scenario, config)
    states, masks = [], []
    for step in range(19):
        if step % 6 == 0:
            states.append(env.state())
            masks.append(np.stack([env.legal_actions(i) for i in range(env.m)]))
        if step < 18:
            # Deterministic add requests. VECEnv skips infeasible requests.
            env.step(2 * ((np.arange(env.m) + step) % env.c))
    return np.concatenate(states), np.concatenate(masks)


@dataclass
class Reading:
    """Only the serialisable metrics persist beyond a before/after comparison."""

    metrics: dict[str, Any]
    decisions: np.ndarray
    parameters: torch.Tensor


@torch.no_grad()
def measure(
    scenario: Scenario, config: dict[str, Any], agents: list[DQNAgent],
    probes: tuple[np.ndarray, np.ndarray], limit: int,
    *, trace_runtime: bool = False,
) -> Reading:
    metrics = runtime_diagnostics(scenario, config, agents, limit, trace_runtime=trace_runtime)
    states, masks = probes
    x = torch.as_tensor(states, device=agents[0].device)
    q = torch.stack([agent.online(x) for agent in agents]).cpu().numpy().astype(float)
    if not np.isfinite(q).all():
        raise FloatingPointError("non-finite probe Q")
    # All networks see all rows with the same legal masks. -1 means stop.
    masked = np.where(masks, q, -np.inf)
    tau = float(config["runtime"]["threshold_tau"])
    decisions = np.where(masked.max(axis=2) < tau, -1, masked.argmax(axis=2))
    legal = q[:, masks]
    stats: dict[str, Any] = {"states": len(states), "legal_pairs": int(masks.sum())}
    if legal.shape[1]:
        means = legal.mean(axis=1)
        center, spread = float(means.mean()), float(means.std())
        stats.update(
            agent_mean=means.tolist(), agent_std=legal.std(axis=1).tolist(),
            mean=center, std=spread, mean_range=float(np.ptp(means)),
            cv=spread / abs(center) if abs(center) > 1e-12 else None,
            same_input_std=float(legal.std(axis=0).mean()),
        )
    else:
        stats.update(agent_mean=[None] * len(agents), agent_std=[None] * len(agents),
                     mean=None, std=None, mean_range=None, cv=None, same_input_std=None)
    stats["action_disagreement_rate"] = float((np.ptp(decisions, axis=0) > 0).mean())
    params = torch.stack([
        torch.nn.utils.parameters_to_vector(a.online.parameters()) for a in agents
    ]).cpu().double()
    metrics["q"] = stats
    metrics["mean_l2_to_center"] = float((params - params.mean(dim=0)).norm(dim=1).mean())
    return Reading(metrics, decisions, params)


@dataclass
class Execution:
    """Accumulate joint-step effects for one episode without changing rewards."""

    selected: int = 0
    rejected: int = 0
    error_sum: float = 0.0
    error_max: float = 0.0
    peak_utilisation: float = 0.0

    def observe(
        self, env: VECEnv, states: np.ndarray, actions: np.ndarray,
        rewards: np.ndarray, previous_times: np.ndarray,
    ) -> None:
        chosen = actions >= 0
        # A successful action can have zero reward. Inspect the actual allocation.
        before = states[:, -(env.c + 1):]
        after = env.plan / env.sc.lam[:, None]
        unchanged = np.isclose(before, after, rtol=0, atol=1e-7).all(axis=1)
        self.selected += int(chosen.sum())
        self.rejected += int((chosen & unchanged).sum())
        errors = np.abs(rewards - (previous_times - env.t_i))[chosen]
        self.error_sum += float(errors.sum())
        self.error_max = max(self.error_max, float(errors.max(initial=0)))
        self.peak_utilisation = max(self.peak_utilisation, float((env.w_e / env.cap).max()))

    def summary(self) -> dict[str, Any]:
        return {
            "selected": self.selected, "rejected": self.rejected,
            "rejection_rate": self.rejected / self.selected if self.selected else None,
            "reward_gap_mae": self.error_sum / self.selected if self.selected else None,
            "reward_gap_max": self.error_max if self.selected else None,
            "peak_edge_utilisation": self.peak_utilisation,
        }


class DiagnosticObserver:
    """Record pre/post effects at every federation boundary and matched local points."""

    def __init__(
        self, scenario: Scenario, config: dict[str, Any], episodes: int, eval_every: int,
        runtime_steps: int, probes: tuple[np.ndarray, np.ndarray], history: dict[str, Any],
        *, restore: Callable | None = None, progress: Callable | None = None,
        trace_runtime: bool = False,
    ) -> None:
        self.scenario, self.config = scenario, config
        self.episodes, self.eval_every, self.runtime_steps = episodes, eval_every, runtime_steps
        self.period = int(config["training"]["federation_every"])
        self.probes, self.history = probes, history
        self.restore, self.progress = restore, progress
        self.trace_runtime = trace_runtime
        self.execution = Execution()
        self.pre: Reading | None = None

    def on_start(self, agents: list[DQNAgent], order_rng: np.random.Generator) -> int:
        self.agents, self.order_rng = agents, order_rng
        if self.restore:
            self.restore(agents, order_rng)
        return len(self.history["episodes"])

    def on_step(
        self, env: VECEnv, states: np.ndarray, actions: np.ndarray,
        rewards: np.ndarray, previous_times: np.ndarray,
    ) -> None:
        self.execution.observe(env, states, actions, rewards, previous_times)

    def read(self) -> Reading:
        return measure(
            self.scenario, self.config, self.agents, self.probes, self.runtime_steps,
            trace_runtime=self.trace_runtime,
        )

    def before_aggregate(self, episode: int) -> None:
        self.pre = self.read()

    def after_episode(self, episode: int, t_train: float, loss: float | None) -> None:
        self.history["episodes"].append({
            "episode": episode, "T_train": t_train, "loss": loss,
            "steps": [a.steps for a in self.agents],
            "epsilon": [a.epsilon for a in self.agents],
            **self.execution.summary(),
        })
        self.execution = Execution()
        row = None
        if episode % self.period == 0 or episode % self.eval_every == 0 or episode == self.episodes:
            post = self.read()
            row = {"episode": episode, **post.metrics}
            if self.pre is not None:
                row["pre"] = self.pre.metrics
                row["delta_T"] = row["T_eval"] - self.pre.metrics["T_eval"]
                row["action_change_rate"] = float((post.decisions != self.pre.decisions).mean())
                shifts = (post.parameters - self.pre.parameters).norm(dim=1)
                row["mean_parameter_change_l2"] = float(shifts.mean())
                self.pre = None
            self.history["evaluations"].append(row)
        if self.progress:
            self.progress(self, episode, row)


def reset_locally(agents: list[DQNAgent]) -> None:
    """Apply exactly the broadcast side effects to each agent's own weights."""
    for agent in agents:
        agent.set_parameters(agent.get_parameters())


def train_group(
    method: str, observer: DiagnosticObserver, seed: int, device: str,
) -> dict[str, Any]:
    """Run the original trainers with evaluation redirected to a separate environment."""
    scenario, config = observer.scenario, observer.config
    kwargs = dict(episodes=observer.episodes, seed=seed, device=device,
                  eval_every=0, verbose=False, observer=observer)
    if method == "federated":
        return train_federated(scenario, config, **kwargs)
    if method == "local_reset":
        agents = build_agents(scenario, config, device=device, seed=seed)
        return train(scenario, config, agents=agents, federate_every=observer.period,
                     aggregate=lambda: reset_locally(agents), **kwargs)
    if method == "local":
        return train(scenario, config, **kwargs)
    raise ValueError(f"unknown diagnostic method: {method}")


def compare_groups(histories: dict[str, Any], episodes: int) -> dict[str, Any]:
    """Only compare completed groups at matching endpoints, even in partial reports."""
    final = {
        name: h["evaluations"][-1]["T_eval"] for name, h in histories.items()
        if h["evaluations"] and h["evaluations"][-1]["episode"] == episodes
    }
    result: dict[str, Any] = {"final_T_eval": final}
    for left, right in (("local_reset", "local"), ("federated", "local_reset"),
                        ("federated", "local")):
        if left in final and right in final:
            result[f"{left}_minus_{right}"] = final[left] - final[right]
    # A good or bad final episode can conceal a very different pattern over K boundaries.
    result["diagnostics"] = {}
    for name, history in histories.items():
        events = history["evaluations"]
        if not events:
            continue
        deltas = [event["delta_T"] for event in events if "pre" in event]
        selected = sum(row["selected"] for row in history["episodes"])
        rejected = sum(row["rejected"] for row in history["episodes"])
        result["diagnostics"][name] = {
            "evaluations": len(events),
            "at_iteration_limit": sum(e["reached_max_iterations"] for e in events),
            "all_no_legal_actions": sum(e["all_no_legal_actions"] for e in events),
            "all_legal_q_below_tau": sum(e["all_legal_q_below_tau"] for e in events),
            "with_repeated_plan": sum(e["repeated_plan_count"] > 0 for e in events),
            "rejection_rate": rejected / selected if selected else None,
            "paired_events": len(deltas),
            "worse_after": sum(dt > 0 for dt in deltas),
            "mean_delta_T": float(np.mean(deltas)) if deltas else None,
        }
    return result
