"""Compare personalized aggregation on Shanghai 1500-03 (seed 7).

Run next to compare_fedavg.py. By default only verify the inputs. --run starts
or resumes 3 new groups. Previous local, FedAvg and soft50 results are read-only.
All comparisons use the original runtime without a cap, after every 10 episodes.
Local_reset keeps each vehicle's own online parameters, synchronizes its target
and resets Adam. It controls for those two operations together.
"""
import argparse
import csv
from functools import partial
import hashlib
import io
import json
from pathlib import Path
from statistics import mean
import time
from uuid import uuid4

import numpy as np
import torch

from scripts import compare_fedavg as prev
from mcmfdrl.train.diagnostics import reset_locally

DEST = prev.ROOT / "results" / "local_weights_1500-03_seed7_ep280"
PREVIOUS = prev.DEST / "comparison.json"
WEIGHTS = {"soft75": 0.75, "soft90": 0.90, "local_reset": 1.0}
BASE = ("local", "fedavg", "soft50")
LABELS = (*BASE, *WEIGHTS)


def aggregate(agents, keep):
    if not 0 <= keep <= 1:
        raise ValueError("Local share must be in [0, 1]")
    if keep == 1:
        reset_locally(agents)
        return
    center = prev.fedavg(agents)
    for agent in agents:
        params = agent.get_parameters()
        agent.set_parameters({k: keep * v + (1 - keep) * center[k]
                              for k, v in params.items()})


def sources():
    sc, old_meta, local, fed = prev.sources()
    raw = PREVIOUS.read_bytes()
    paired = json.loads(raw)
    if not paired["complete"] or paired["meta"] != old_meta or prev.KEEP != 0.5:
        raise ValueError("The completed 50% comparison and the current inputs must match.")
    cfg = old_meta["config"]
    if (cfg["training"]["episodes"], cfg["training"]["federation_every"]) != (280, 10):
        raise ValueError("Expected 280 episodes and aggregation every 10 episodes")
    episodes = list(range(10, 281, 10))
    curves = {}
    for group in ("fedavg", "soft"):
        h = paired["histories"][group]
        if ([e["episode"] for e in h["episodes"]] != list(range(1, 281))
                or [e["episode"] for e in h["evaluations"]] != episodes):
            raise ValueError(f"Incomplete prior history for {group}")
        curves[group] = {e["episode"]: e[group] for e in h["evaluations"]}
    baseline = []
    for ep in episodes:
        if curves["fedavg"][ep]["T_by_step"] != fed[ep]["T_by_step"]:
            raise ValueError(f"FedAvg baseline differs at episode {ep}")
        row = {"episode": ep}
        for k, ev in zip(BASE, (local[ep], curves["fedavg"][ep], curves["soft"][ep])):
            if ev["T_eval"] != ev["T_by_step"][-1] or not np.isfinite(ev["T_eval"]):
                raise ValueError(f"Invalid {k} evaluation at episode {ep}")
            row[k] = ev["T_eval"]
        baseline.append(row)
    meta = dict(format="local-weights-v1", previous_run=paired["run_id"],
                previous_sha256=hashlib.sha256(raw).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                source_meta=old_meta, runtime_cap=None, weights=WEIGHTS,
                eval_interval=10, seed=old_meta["settings"]["seed"], config=cfg)
    return sc, meta, baseline


def rows_for(report):
    rows = {r["episode"]: r.copy() for r in report["baseline"]}
    for name, history in report["histories"].items():
        for ev in history["evaluations"]:
            post = ev["post"]
            row = rows[ev["episode"]]
            row[name] = post["T_eval"]
            row[name + "_pre"] = ev["pre"]["T_eval"]
            row[name + "_delta"] = post["T_eval"] - ev["pre"]["T_eval"]
            row[name + "_peak"] = post["runtime_trace"]["summary"]["peak_edge_utilisation"]
            row[name + "_repeats"] = post["repeated_plan_count"]
            row[name + "_offload"] = post["offload_fraction"]
    return list(rows.values())


def summary(rows):
    result = {}
    for k in LABELS:
        times = [r[k] for r in rows]
        entry = dict(mean=mean(times), last10=mean(times[-10:]), final=times[-1],
                     worst=max(times), wins_vs_local=sum(r[k] < r["local"] for r in rows),
                     last10_minus_local=mean(r[k] - r["local"] for r in rows[-10:]),
                     last10_minus_reset=mean(r[k] - r["local_reset"] for r in rows[-10:]))
        if k in WEIGHTS:
            entry["mean_post_minus_pre"] = mean(r[k + "_delta"] for r in rows)
        result[k] = entry
    return result


def export_csv(rows):
    fields = ["episode", *LABELS] + [k + suffix for k in WEIGHTS
                                    for suffix in ("_pre", "_delta", "_peak", "_repeats", "_offload")]
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    try:
        prev._replace_text(DEST / "comparison.csv", buf.getvalue())
    except PermissionError:
        print("CSV locked. JSON saved. Close Excel and repeat the command to refresh CSV.")


def persist(report):
    rows = rows_for(report)
    if report["complete"]:
        report["summary"] = summary(rows)
    prev._replace_text(DEST / "comparison.json", json.dumps(report, allow_nan=False))
    export_csv(rows)


class Observer:
    def __init__(self, sc, report, group):
        self.sc, self.report, self.group = sc, report, group
        self.cfg = report["meta"]["config"]
        self.hist = report["histories"].setdefault(group, {"episodes": [], "evaluations": []})
        self.path = DEST / (group + ".pt")
        self.pre = None

    def on_start(self, agents, order_rng):
        self.agents, self.rng = agents, order_rng
        if self.hist["episodes"]:
            prev.restore_checkpoint(self.path, self.report["run_id"], self.group,
                                    self.hist, agents, order_rng)
        self.completed = len(self.hist["episodes"])
        self.start = time.perf_counter()
        return self.completed

    def on_step(self, *args):
        pass

    def before_aggregate(self, episode):
        self.pre = prev.evaluate(self.sc, self.cfg, self.agents, limited=False)

    def after_episode(self, episode, t_train, loss):
        self.hist["episodes"].append(dict(episode=episode, T_train=t_train, loss=loss))
        total = self.cfg["training"]["episodes"]
        if episode == 1 or episode % 5 == 0:
            eta = (time.perf_counter() - self.start) * (total - episode) / (episode - self.completed)
            print(f"[{self.group}] {episode}/{total} T_train={t_train:.5f} ETA_group={eta:.0f}s",
                  flush=True)
        if episode % self.report["meta"]["eval_interval"]:
            return
        if self.pre is None:
            raise RuntimeError("Missing pre-aggregation evaluation")
        post = prev.evaluate(self.sc, self.cfg, self.agents, limited=False)
        if self.group == "local_reset" and post["T_by_step"] != self.pre["T_by_step"]:
            raise RuntimeError("Reset unexpectedly changed online decisions")
        delta = post["T_eval"] - self.pre["T_eval"]
        self.hist["evaluations"].append(dict(episode=episode, pre=self.pre, post=post))
        print(f"  pre={self.pre['T_eval']:.5f} post={post['T_eval']:.5f} delta={delta:+.5f}",
              flush=True)
        self.pre = None
        persist(self.report)
        prev.save_checkpoint(self.path, self.report["run_id"], self.group,
                             episode, self.agents, self.rng)


def run(sc, meta, baseline):
    path = DEST / "comparison.json"
    if path.exists():
        report = json.loads(path.read_bytes())
        if report["meta"] != meta or report["baseline"] != baseline:
            raise ValueError("Existing run does not match current inputs. No files changed.")
    else:
        DEST.mkdir(exist_ok=False)
        report = dict(meta=meta, baseline=baseline, run_id=uuid4().hex, histories={}, complete=False)
        persist(report)
    cfg = meta["config"]
    total, period = cfg["training"]["episodes"], cfg["training"]["federation_every"]
    if not report["complete"]:
        for group, keep in WEIGHTS.items():
            observer = Observer(sc, report, group)
            if observer.hist.get("finished"):
                continue
            print(f"Starting {group}, local share {keep:.0%}, CPU, {total} episodes", flush=True)
            agents = prev.build_agents(sc, cfg, device="cpu", seed=meta["seed"])
            prev.train(sc, cfg, agents=agents, episodes=total, seed=meta["seed"], device="cpu",
                       eval_every=0, verbose=False, observer=observer,
                       aggregate=partial(aggregate, agents, keep), federate_every=period)
            # If interrupted between the last checkpoint and its completion
            # marker, restore_checkpoint may already have recovered all episodes.
            if (len(observer.hist["episodes"]) != total or
                    [e["episode"] for e in observer.hist["evaluations"]]
                    != [r["episode"] for r in baseline]):
                raise RuntimeError(f"Incomplete evaluation history for {group}")
            observer.hist["finished"] = True
            persist(report)
            del agents, observer
        report["complete"] = True
        persist(report)
    else:
        print("Already complete.")
        export_csv(rows_for(report))
    for name, s in report["summary"].items():
        print(f"{name:12s} mean={s['mean']:.5f}s last10={s['last10']:.5f}s "
              f"final={s['final']:.5f}s wins_vs_local={s['wins_vs_local']}")
    print("Done.", path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="start or resume the three groups")
    args = parser.parse_args()
    sc, meta, baseline = sources()
    print("Shanghai 1500-03, 45 vehicles, seed 7. Local, FedAvg and soft50 validated.")
    print("New groups: soft75, soft90, local_reset. 280 episodes each. No runtime cap.")
    print("Output:", DEST)
    if not args.run:
        print("Read-only preview. Use --run to start or resume.")
        return
    torch.set_num_threads(meta["source_meta"]["settings"]["threads"])
    run(sc, meta, baseline)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Repeat the same command to resume from the last saved checkpoint.")
        raise SystemExit(130)
