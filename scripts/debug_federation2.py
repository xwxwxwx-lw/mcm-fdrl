"""Controlled experiment: local vs federated at different aggregation periods."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcmfdrl.config import load_config, set_in
from mcmfdrl.env.scenario import build_scenario
from mcmfdrl.train.federated import train_federated
from mcmfdrl.train.local import train

EPISODES = 200
AREA = {"name": "1000", "size_m": 1000, "n_edges": 4, "m_vehicles": 4}


def run(label: str, cfg, sc) -> float:
    federate_every = int(cfg["training"]["federation_every"])
    if federate_every > 0:
        hist = train_federated(sc, cfg, episodes=EPISODES, seed=7, eval_every=EPISODES, verbose=False)
    else:
        hist = train(sc, cfg, episodes=EPISODES, seed=7, eval_every=EPISODES, verbose=False)
    t = hist["T_eval"][-1] if hist["T_eval"] else float("nan")
    print(f"{label:22s} final T = {t:6.3f}")
    return t


def main() -> None:
    base = load_config()
    sc = build_scenario(base, AREA, seed=21)

    print(f"scenario: M={sc.m_vehicles}, N={sc.n_edges}, c={sc.c}, "
          f"episodes={EPISODES}\n")

    run("no federation", set_in(base, "training.federation_every", 0), sc)
    run("fed every 2", set_in(base, "training.federation_every", 2), sc)
    run("fed every 10", set_in(base, "training.federation_every", 10), sc)


if __name__ == "__main__":
    main()
