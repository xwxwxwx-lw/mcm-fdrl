"""Small-scale training + exhaustive-optimality check (Phase 1 acceptance).

M=3, N=1 (c=1) is the largest instance where the full grid of plans can still be
enumerated: each vehicle chooses k * theta of its lambda to offload, k in 0..25,
so 26^3 = 17576 plans.  The DQN policy is compared against that oracle.

Run with:  python -m scripts.train_small
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcmfdrl.config import load_config, set_in
from mcmfdrl.env.scenario import build_scenario, initial_plan
from mcmfdrl.metrics import system_response_time
from mcmfdrl.runtime.decision import run_runtime_loop
from mcmfdrl.train.local import _policy, train

AREA = {"name": "micro", "size_m": 1000, "n_edges": 1, "m_vehicles": 3}
EPISODES = 600


def exhaustive_optimum(sc, mode: str, n_levels: int) -> tuple[float, tuple[int, ...]]:
    lam = float(sc.lam[0])
    theta = 0.04 * lam
    best_t, best_combo = np.inf, None
    for combo in itertools.product(range(n_levels + 1), repeat=sc.m_vehicles):
        plan = np.zeros((sc.m_vehicles, sc.c + 1))
        for i, k in enumerate(combo):
            offload = min(k * theta, lam)
            plan[i, 0] = lam - offload
            plan[i, 1] = offload
        t, _ = system_response_time(sc, plan, mode=mode)
        if t < best_t:
            best_t, best_combo = t, combo
    return best_t, best_combo


def main() -> int:
    cfg = set_in(load_config(), "scenarios.connected_edges", 1)
    cfg = set_in(cfg, "training.steps_per_episode", 25)
    cfg = set_in(cfg, "runtime.threshold_tau", 0.03)

    sc = build_scenario(cfg, AREA, seed=5)
    lam, theta = float(sc.lam[0]), 0.04 * float(sc.lam[0])
    n_levels = int(round(lam / theta))

    t_all_local, _ = system_response_time(sc, initial_plan(sc), mode="fraction")

    print(f"micro scenario: M={sc.m_vehicles}, N={sc.n_edges}, c={sc.c}, "
          f"lambda={lam}, theta={theta:.4f}, levels={n_levels}")
    print(f"all-local T = {t_all_local:.4f} s\n")

    print("training ...")
    history = train(sc, cfg, episodes=EPISODES, seed=11, eval_every=100)

    env, agents = history["env"], history["agents"]
    env.reset()
    _, t_dqn, iterations = run_runtime_loop(
        env,
        _policy(agents),
        tau=float(cfg["runtime"]["threshold_tau"]),
        max_iterations=int(cfg["training"]["steps_per_episode"]),
    )

    t_opt, combo = exhaustive_optimum(sc, env.mode, n_levels)
    gap = (t_dqn - t_opt) / t_opt * 100

    print("\n== Phase 1 acceptance ==")
    print(f"  exhaustive optimum : {t_opt:.4f} s  (offload levels {combo})")
    print(f"  DQN runtime policy : {t_dqn:.4f} s  ({iterations} adjustment rounds)")
    print(f"  all-local          : {t_all_local:.4f} s")
    print(f"  gap vs optimum     : {gap:+.2f}%")

    ok = gap <= 10.0
    print(f"\nacceptance (DQN within 10% of exhaustive optimum): "
          f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
