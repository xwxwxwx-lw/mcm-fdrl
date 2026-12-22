"""Diagnostic: does FedAvg destabilise, and when?"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcmfdrl.config import load_config, set_in
from mcmfdrl.env.scenario import build_scenario
from mcmfdrl.train.federated import train_federated

AREA = {"name": "1000", "size_m": 1000, "n_edges": 4, "m_vehicles": 5}


def main() -> None:
    config = set_in(load_config(), "training.federation_every", 10)
    sc = build_scenario(config, AREA, seed=21)

    # sanity: does set_parameters actually rebuild the optimizer?
    from mcmfdrl.train.local import build_agents
    agents = build_agents(sc, config, seed=0)
    before = agents[0].optimizer
    agents[0].set_parameters(agents[1].get_parameters())
    print("optimizer replaced on set_parameters:", before is not agents[0].optimizer)

    history = train_federated(
        sc, config, episodes=60, seed=7, eval_every=5, verbose=False
    )
    print("\nepisode | T_eval | T_train")
    for ep, t_eval, t_train in zip(
        history["eval_episode"], history["T_eval"], history["T_train"][4::5]
    ):
        print(f"{ep:7d} | {t_eval:6.3f} | {t_train:6.3f}")

    agents = history["agents"]
    qs = np.stack([a.q_values(np.zeros(5 * sc.c + 3, dtype=np.float32)) for a in agents])
    print("\nQ at zero-state after training:\n", np.round(qs, 3))


if __name__ == "__main__":
    main()
