"""Scale experiment: does the federated handicap shrink as M grows?

Hypothesis under test: FedAvg hurts at M=4 because too few, too heterogeneous
clients are averaged (strong regularisation toward the mean).  If that is the
mechanism, the federated/local gap at a fixed episode budget should shrink as M
grows toward the paper's 18-80 range.

Run with:  python -m scripts.scale_experiment
"""

from __future__ import annotations

import json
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

EPISODES = 200
VEHICLES = [4, 8, 12]
N_EDGES = 4
SEED = 7
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def main() -> int:
    cfg = load_config()
    rows = []

    for m in VEHICLES:
        area = {"name": f"M{m}", "size_m": 1000, "n_edges": N_EDGES, "m_vehicles": m}
        sc = build_scenario(cfg, area, seed=21)

        print(f"\n=== M={m} ===", flush=True)
        fed = train_federated(sc, cfg, episodes=EPISODES, seed=SEED, eval_every=50, verbose=True)
        loc = train(sc, cfg, episodes=EPISODES, seed=SEED, eval_every=50, verbose=True)

        row = {
            "vehicles": m,
            "episodes": EPISODES,
            "federated_eval": fed["T_eval"],
            "local_eval": loc["T_eval"],
            "eval_episodes": fed["eval_episode"],
            "federated_final": fed["T_eval"][-1],
            "local_final": loc["T_eval"][-1],
            "gap_pct": (fed["T_eval"][-1] - loc["T_eval"][-1]) / loc["T_eval"][-1] * 100,
        }
        rows.append(row)
        print(f"M={m}: federated {row['federated_final']:.3f} s, "
              f"local {row['local_final']:.3f} s, gap {row['gap_pct']:+.1f}%", flush=True)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "scale_experiment.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    FIGURES.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
    for row in rows:
        ax.plot(row["eval_episodes"], row["federated_eval"], marker="o", ms=3,
                label=f"federated, M={row['vehicles']}")
        ax.plot(row["eval_episodes"], row["local_eval"], marker="s", ms=3, ls="--",
                label=f"local, M={row['vehicles']}")
    ax.set_xlabel("training episode")
    ax.set_ylabel("average response time T (s)")
    ax.set_title(f"Federation handicap vs number of clients ({EPISODES} episodes)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out = FIGURES / "scale_experiment.png"
    fig.savefig(out)

    print("\n== summary ==")
    print(f"{'M':>3} | {'federated':>10} | {'local':>8} | {'gap':>8}")
    for row in rows:
        print(f"{row['vehicles']:>3} | {row['federated_final']:>10.3f} | "
              f"{row['local_final']:>8.3f} | {row['gap_pct']:>+7.1f}%")
    print(f"\nsaved {out}")

    gaps = [abs(row["gap_pct"]) for row in rows]
    shrinking = gaps[-1] < gaps[0]
    print(f"|gap| {gaps[0]:.1f}% -> {gaps[-1]:.1f}%: "
          f"{'SHRINKS with M (hypothesis supported)' if shrinking else 'does NOT shrink'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
