"""Greedy best-response demo on a paper-scale scenario.

Shows that the environment and the incremental reward behave sensibly: starting
from the all-local plan, a one-step-lookahead greedy policy should push the
average response time down substantially within the 25 adjustment rounds the
paper allows per episode.

Run with:  python -m scripts.demo_greedy
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcmfdrl.config import load_config
from mcmfdrl.env.scenario import build_scenario
from mcmfdrl.env.vec_env import VECEnv

AREA = {"name": "1000", "size_m": 1000, "n_edges": 4, "m_vehicles": 20}


def best_local_action(env: VECEnv, i: int) -> tuple[int, float]:
    """Try every legal action for agent ``i`` and return the best one."""
    best_action, best_reward = -1, 0.0
    for a in np.flatnonzero(env.legal_actions(i)):
        before, after = env.apply_action(i, int(a))
        reward = before - after
        env.apply_action(i, int(a) ^ 1)  # undo (even<->odd)
        if reward > best_reward:
            best_action, best_reward = int(a), reward
    return best_action, best_reward


def main() -> int:
    cfg = load_config()
    sc = build_scenario(cfg, AREA, seed=42)
    env = VECEnv(sc, cfg)

    rounds = int(cfg["training"]["steps_per_episode"])
    history = [float(np.mean(env.t_i))]

    print(f"scenario: {sc.n_edges} edges, {sc.m_vehicles} vehicles, c={sc.c}, "
          f"area {sc.size_m:.0f} m, mode={env.mode}")
    print(f"edge capacity : {np.round(sc.edge_capacity, 2)} task/s")
    print(f"edge density  : {np.round(sc.density, 2)} vehicles/edge")
    print(f"\nround  0  T = {history[0]:7.4f} s   (all local)\n")

    for r in range(1, rounds + 1):
        moved = 0
        for i in range(sc.m_vehicles):
            action, reward = best_local_action(env, i)
            if action >= 0:
                env.apply_action(i, action)
                moved += 1
        history.append(float(np.mean(env.t_i)))
        print(f"round {r:2d}  T = {history[-1]:7.4f} s   moves={moved}")

    improvement = (history[0] - history[-1]) / history[0] * 100
    print(f"\nall-local T = {history[0]:.4f} s -> greedy T = {history[-1]:.4f} s "
          f"({improvement:.2f}% lower)")

    feasible = np.all(env.w_v < sc.mu_v) and np.all(env.w_e < sc.edge_capacity)
    print(f"constraints C3/C4 hold: {'yes' if feasible else 'NO'}")
    print(f"total volume preserved: "
          f"{'yes' if np.allclose(env.plan.sum(axis=1), sc.lam) else 'NO'}")

    return 0 if improvement > 0 and feasible else 1


if __name__ == "__main__":
    raise SystemExit(main())
