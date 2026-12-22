"""Is FedAvg itself destructive? Compare individual vs averaged policies."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcmfdrl.config import load_config
from mcmfdrl.env.scenario import build_scenario
from mcmfdrl.env.vec_env import VECEnv
from mcmfdrl.runtime.decision import run_runtime_loop
from mcmfdrl.train.federated import fedavg
from mcmfdrl.train.local import _policy, train

AREA = {"name": "1000", "size_m": 1000, "n_edges": 4, "m_vehicles": 4}


def policy_t(env, agents, tau=0.03) -> float:
    env.reset()
    _, t, iters = run_runtime_loop(env, _policy(agents), tau, max_iterations=25)
    return t, iters


def main() -> None:
    cfg = load_config()
    sc = build_scenario(cfg, AREA, seed=21)
    env = VECEnv(sc, cfg)

    print("training 100 episodes locally ...")
    hist = train(sc, cfg, episodes=100, seed=7, eval_every=100, verbose=False)
    agents = hist["agents"]

    print("\nindividual policies:")
    ts = []
    for i, agent in enumerate(agents):
        t, iters = policy_t(env, [agent] * sc.m_vehicles)
        ts.append(t)
        print(f"  agent {i}: T={t:.3f}  iters={iters}")

    print("\nQ at a mid-plan state:")
    env.reset()
    for _ in range(6):
        env.step(np.zeros(sc.m_vehicles, dtype=int))
    states = env.state()
    for i, agent in enumerate(agents):
        print(f"  agent {i}: {np.round(agent.q_values(states[i]), 3)}")

    averaged = fedavg(agents)
    for agent in agents:
        agent.set_parameters(averaged)

    t_avg, iters = policy_t(env, agents)
    print(f"\naveraged policy: T={t_avg:.3f}  iters={iters}")
    print(f"mean individual: T={np.mean(ts):.3f}")


if __name__ == "__main__":
    main()
