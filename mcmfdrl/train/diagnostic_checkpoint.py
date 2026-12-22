"""Episode-boundary state for the diagnostic runner's existing DQN trainers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..agents.dqn import DQNAgent

_ARRAYS = ("states", "actions", "rewards", "next_states", "next_legal", "dones")


def _agent_state(agent: DQNAgent) -> dict[str, Any]:
    replay = agent.buffer
    return {
        "online": agent.online.state_dict(), "target": agent.target.state_dict(),
        "optimizer": agent.optimizer.state_dict(), "steps": agent.steps,
        "rng": agent._rng.bit_generator.state,
        "replay_rng": replay._rng.bit_generator.state, "cursor": replay._cursor,
        # Only occupied rows, in physical ring order. torch.from_numpy on the
        # sliced array exposes just this slice as its storage.
        "replay": {k: torch.from_numpy(getattr(replay, k)[:len(replay)]) for k in _ARRAYS},
    }


def save_checkpoint(
    path: Path, run_id: str, method: str, episode: int,
    agents: list[DQNAgent], order_rng: np.random.Generator,
) -> None:
    """Save one active group's state after its corresponding JSON has been saved."""
    state = {
        "run_id": run_id, "method": method, "episode": episode,
        "order_rng": order_rng.bit_generator.state,
        "agents": [_agent_state(a) for a in agents],
    }
    temp = path.with_name(f".{path.name}.{run_id}.tmp")
    try:
        torch.save(state, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def restore_checkpoint(
    path: Path, run_id: str, method: str, history: dict[str, Any],
    agents: list[DQNAgent], order_rng: np.random.Generator,
) -> None:
    """Discard only progress beyond the last recoverable boundary of this group."""
    completed = 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["run_id"] != run_id:
            raise ValueError("checkpoint and report belong to different runs")
        # A single checkpoint may still refer to the preceding, completed group.
        if state["method"] == method:
            completed = state["episode"]
            if not 0 < completed <= len(history["episodes"]):
                raise ValueError("checkpoint episode inconsistent with report")
            order_rng.bit_generator.state = state["order_rng"]
            for agent, saved in zip(agents, state["agents"], strict=True):
                agent.online.load_state_dict(saved["online"])
                agent.target.load_state_dict(saved["target"])
                agent.optimizer.load_state_dict(saved["optimizer"])
                agent.steps = saved["steps"]
                agent._rng.bit_generator.state = saved["rng"]
                replay = agent.buffer
                replay._rng.bit_generator.state = saved["replay_rng"]
                replay._cursor = saved["cursor"]
                replay._size = len(saved["replay"]["actions"])
                for key in _ARRAYS:
                    getattr(replay, key)[:len(replay)] = saved["replay"][key].numpy()
    del history["episodes"][completed:]
    history["evaluations"] = [
        row for row in history["evaluations"] if row["episode"] <= completed
    ]
    print(f"[{method}] resume from episode {completed}", flush=True)
