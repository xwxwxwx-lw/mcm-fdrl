"""Long-horizon convergence: federated vs local at 1000 episodes.

Motivation: at 200-300 episodes FedAvg measurably hurts because the local
Q-functions leave the shared basin (their Q scales differ by ~4x).  The paper
trains 7200 episodes, so the question is whether federation recovers once the
local models have had time to calibrate against the same reward scale.

Run with:  python -m scripts.convergence_long
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcmfdrl.config import load_config
from mcmfdrl.env.scenario import build_scenario
from mcmfdrl.train.federated import train_federated
from mcmfdrl.train.local import train

EPISODES = 1000
AREA = {"name": "1000", "size_m": 1000, "n_edges": 4, "m_vehicles": 4}
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"


def main() -> None:
    cfg = load_config()
    sc = build_scenario(cfg, AREA, seed=21)

    print(f"scenario M={sc.m_vehicles} N={sc.n_edges} c={sc.c}, {EPISODES} episodes")
    fed = train_federated(sc, cfg, episodes=EPISODES, seed=7, eval_every=100, verbose=False)
    loc = train(sc, cfg, episodes=EPISODES, seed=7, eval_every=100, verbose=False)

    print("\nepisode |  federated |    local")
    for ep, tf, tl in zip(fed["eval_episode"], fed["T_eval"], loc["T_eval"]):
        print(f"{ep:7d} | {tf:10.3f} | {tl:8.3f}")

    FIG_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
    ax.plot(fed["eval_episode"], fed["T_eval"], marker="o", ms=3, lw=2,
            label="MCM-FDRL (FedAvg every 10 episodes)")
    ax.plot(loc["eval_episode"], loc["T_eval"], marker="s", ms=3, lw=1.6, ls="--",
            label="MCM-FDRL without federation")
    ax.set_xlabel("training episode")
    ax.set_ylabel("average response time T (s)")
    ax.set_title("Federated vs local convergence")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = FIG_DIR / "fig8_long.png"
    fig.savefig(out)
    print(f"\nsaved {out}")

    print(f"\nfinal: federated {fed['T_eval'][-1]:.3f} s, local {loc['T_eval'][-1]:.3f} s")


if __name__ == "__main__":
    main()
