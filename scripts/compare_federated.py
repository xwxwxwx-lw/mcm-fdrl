"""Federated vs local-only convergence on one scenario (Fig. 8 analogue).

The paper reports that federated training overtakes centralised training after
roughly 2000 episodes and stabilises near 6500 (Fig. 8).  At this stage only the
federated and non-federated versions of MCM-FDRL exist, so the comparison is
between those two; the six baselines arrive in Phase 3.

Run with:  python -m scripts.compare_federated
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcmfdrl.config import load_config, set_in
from mcmfdrl.env.scenario import build_scenario
from mcmfdrl.train.federated import train_federated
from mcmfdrl.train.local import train

EPISODES = 300
AREA = {"name": "1000", "size_m": 1000, "n_edges": 4, "m_vehicles": 5}
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"


def run(label: str, scenario, config, federated: bool, seed: int = 7) -> dict:
    print(f"training [{label}] for {EPISODES} episodes ...")
    if federated:
        return train_federated(scenario, config, episodes=EPISODES, seed=seed,
                               eval_every=25, verbose=False)
    return train(scenario, config, episodes=EPISODES, seed=seed,
                 eval_every=25, verbose=False)


def main() -> int:
    config = set_in(load_config(), "training.federation_every", 10)
    scenario = build_scenario(config, AREA, seed=21)

    fed = run("federated", scenario, config, federated=True)
    local = run("local-only", scenario, config, federated=False)
    all_local = float(fed["T_eval"][0]) if fed["T_eval"] else float("nan")

    FIG_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)

    ax.plot(fed["eval_episode"], fed["T_eval"], marker="o", ms=3,
            label="MCM-FDRL (FedAvg every 10 episodes)", lw=2)
    ax.plot(local["eval_episode"], local["T_eval"], marker="s", ms=3,
            label="MCM-FDRL without federation", lw=1.6, ls="--")

    ax.set_xlabel("training episode")
    ax.set_ylabel("average response time T (s)")
    ax.set_title("Convergence (Fig. 8 analogue, single seed)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = FIG_DIR / "fig8_federated_vs_local.png"
    fig.savefig(out)
    print(f"\nsaved {out}")

    print("\n== summary ==")
    print(f"  federated  final T = {fed['T_eval'][-1]:.4f} s "
          f"(best {min(fed['T_eval']):.4f} at episode "
          f"{fed['eval_episode'][int(np.argmin(fed['T_eval']))]})")
    print(f"  local-only final T = {local['T_eval'][-1]:.4f} s "
          f"(best {min(local['T_eval']):.4f} at episode "
          f"{local['eval_episode'][int(np.argmin(local['T_eval']))]})")
    print(f"  first eval T       = {all_local:.4f} s  (all-local baseline)")

    gap = (local["T_eval"][-1] - fed["T_eval"][-1]) / local["T_eval"][-1] * 100
    print(f"  federated vs local : {gap:+.2f}% at the end of training")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
