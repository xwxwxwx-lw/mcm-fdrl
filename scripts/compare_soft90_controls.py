"""Shanghai 1500-03, seed 7. Two-factor comparison at 90% local weight.

Only the extra target synchronization and Adam reset at aggregation vary.
The DQN's normal periodic sync remains active. Default is read-only.
Run alongside compare_local_weights.py and compare_fedavg.py.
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

import torch
from scripts import compare_local_weights as weights
from scripts.compare_local_weights import prev

SOURCE = weights.DEST / "comparison.json"
DEST = prev.ROOT / "results" / "soft90_controls_1500-03_seed7_ep280"
GROUPS = {
    "A": dict(reset_adam=True, extra_sync=True),
    "B": dict(reset_adam=False, extra_sync=True),
    "C": dict(reset_adam=True, extra_sync=False),
    "D": dict(reset_adam=False, extra_sync=False),
}
KEEP = 0.90
LABELS = ("local", *GROUPS)


def aggregate(agents, *, reset_adam, extra_sync):
    # load_state_dict copies in place, so retained Adam moments still refer
    # to the online parameters. Both switches act AFTER the same blend.
    center = prev.fedavg(agents)
    for agent in agents:
        mixed = {k: KEEP * v + (1 - KEEP) * center[k]
                 for k, v in agent.get_parameters().items()}
        agent.online.load_state_dict(mixed)
        if extra_sync:
            agent.sync_target()
        if reset_adam:
            agent.optimizer = torch.optim.Adam(agent.online.parameters(), lr=agent.lr)


def sources():
    sc, meta, baseline = weights.sources()
    raw = SOURCE.read_bytes()
    p = json.loads(raw)
    if (not p["complete"] or p["meta"] != meta or p["baseline"] != baseline
            or meta["weights"]["soft90"] != KEEP or meta["runtime_cap"] is not None):
        raise ValueError("Completed 90% experiment with matching settings required.")
    h = p["histories"]["soft90"]
    cfg = meta["config"]
    period = cfg["training"]["federation_every"]
    total = cfg["training"]["episodes"]
    if (not h["finished"] or [e["episode"] for e in h["episodes"]] != list(range(1,total+1))
            or [e["episode"] for e in h["evaluations"]] != list(range(period,total+1,period))
            or p["summary"] != weights.summary(weights.rows_for(p))):
        raise ValueError("Incomplete or inconsistent 90% reference.")
    rows = []
    for old, ev in zip(baseline, h["evaluations"], strict=True):
        row = dict(episode=old["episode"], local=old["local"])
        add_metrics(row, "A", ev)
        rows.append(row)
    first = h["evaluations"][0]
    info = dict(format="soft90-controls-v1", previous_run=p["run_id"],
                source_sha256=hashlib.sha256(raw).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scenario=meta["source_meta"]["scenario"], groups=GROUPS,
                keep=KEEP, config=cfg, seed=meta["seed"], device="cpu",
                threads=meta["source_meta"]["settings"]["threads"], runtime_cap=None,
                eval_interval=period, first={k:first[k]["T_by_step"] for k in ("pre","post")})
    return sc, info, rows


def add_metrics(row, group, ev):
    post = ev["post"]
    row[group] = post["T_eval"]
    row[group+"_pre"] = ev["pre"]["T_eval"]
    row[group+"_delta"] = post["T_eval"] - ev["pre"]["T_eval"]
    row[group+"_peak"] = post["runtime_trace"]["summary"]["peak_edge_utilisation"]
    row[group+"_repeats"] = post["repeated_plan_count"]
    row[group+"_offload"] = post["offload_fraction"]


def rows_for(report):
    rows = {r["episode"]: r.copy() for r in report["baseline"]}
    for name, h in report["histories"].items():
        for ev in h["evaluations"]:
            add_metrics(rows[ev["episode"]], name, ev)
    return list(rows.values())


def contrasts(rows):
    # Positive differences mean the change increased latency, in seconds.
    a, b, c, d = (mean(r[k] for r in rows) for k in GROUPS)
    return dict(keep_adam_with_sync=b-a, keep_adam_without_sync=d-c,
                skip_sync_with_reset=c-a, skip_sync_without_reset=d-b,
                interaction=(d-c)-(b-a))


def summary(rows):
    out = {}
    for k in LABELS:
        ts = [r[k] for r in rows]
        out[k] = dict(mean=mean(ts), last10=mean(ts[-10:]), final=ts[-1], worst=max(ts),
                      last10_minus_local=mean(r[k]-r["local"] for r in rows[-10:]),
                      last10_wins=sum(r[k] < r["local"] for r in rows[-10:]),
                      wins=sum(r[k] < r["local"] for r in rows))
    return out


def export_csv(rows):
    fields = ["episode", *LABELS] + [k + suffix for k in GROUPS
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
        report["contrasts_s"] = dict(all=contrasts(rows), last10=contrasts(rows[-10:]))
    prev._replace_text(DEST / "comparison.json", json.dumps(report, allow_nan=False))
    export_csv(rows)


class Observer(weights.Observer):
    def __init__(self, sc, report, group):
        super().__init__(sc, report, group)
        self.path = DEST / (group + ".pt")

    def after_episode(self, episode, t_train, loss):
        self.hist["episodes"].append(dict(episode=episode, T_train=t_train, loss=loss))
        total = self.cfg["training"]["episodes"]
        if episode == 1 or episode % 5 == 0:
            eta = (time.perf_counter()-self.start)*(total-episode)/(episode-self.completed)
            print(f"[{self.group}] {episode}/{total} T_train={t_train:.5f} ETA_group={eta:.0f}s",
                  flush=True)
        period = self.report["meta"]["eval_interval"]
        if episode % period:
            return
        if self.pre is None:
            raise RuntimeError("Missing pre-aggregation evaluation")
        post = prev.evaluate(self.sc, self.cfg, self.agents, limited=False)
        ev = dict(episode=episode, pre=self.pre, post=post)
        if episode == period:
            # Neither switch can affect the online policy until the next update.
            for phase, trace in self.report["meta"]["first"].items():
                if ev[phase]["T_by_step"] != trace:
                    raise RuntimeError(f"First {phase} trajectory differs from A. Check CPU and package versions.")
        self.hist["evaluations"].append(ev)
        ref = self.report["baseline"][episode//period-1]
        print(f"  local={ref['local']:.5f} A={ref['A']:.5f} "
              f"pre={self.pre['T_eval']:.5f} post={post['T_eval']:.5f}", flush=True)
        self.pre = None
        persist(self.report)
        prev.save_checkpoint(self.path, self.report["run_id"], self.group,
                             episode, self.agents, self.rng)


def run(sc, meta, baseline):
    path = DEST / "comparison.json"
    if path.exists():
        report = json.loads(path.read_bytes())
        if report["meta"] != meta or report["baseline"] != baseline:
            raise ValueError("Existing run settings or inputs changed. No files changed.")
    else:
        DEST.mkdir(exist_ok=False)
        report = dict(meta=meta, baseline=baseline, run_id=uuid4().hex, histories={}, complete=False)
        persist(report)
    if report["complete"]:
        print("Already complete.")
        export_csv(rows_for(report))
    else:
        cfg = meta["config"]
        total = cfg["training"]["episodes"]
        for group in ("B", "C", "D"):
            obs = Observer(sc, report, group)
            if obs.hist.get("finished"):
                continue
            print(f"Starting {group} {GROUPS[group]} CPU, {total} episodes", flush=True)
            agents = prev.build_agents(sc, cfg, device="cpu", seed=meta["seed"])
            prev.train(sc, cfg, agents=agents, episodes=total, seed=meta["seed"], device="cpu",
                       eval_every=0, verbose=False, observer=obs,
                       aggregate=partial(aggregate, agents, **GROUPS[group]),
                       federate_every=cfg["training"]["federation_every"])
            if (len(obs.hist["episodes"]) != total or
                    [e["episode"] for e in obs.hist["evaluations"]] != [r["episode"] for r in baseline]):
                raise RuntimeError(f"Incomplete group {group}")
            obs.hist["finished"] = True
            persist(report)
            del agents, obs
        report["complete"] = True
        persist(report)
    for name, s in report["summary"].items():
        print(f"{name:6s} mean={s['mean']:.5f}s last10={s['last10']:.5f}s final={s['final']:.5f}s "
              f"last10_minus_local={s['last10_minus_local']*1000:+.2f}ms")
    print("Done.", path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="start or resume B, C and D")
    args = parser.parse_args()
    sc, meta, baseline = sources()
    print("Shanghai 1500-03, seed 7. Local and A validated. 90% local, no runtime cap.")
    print("B, C, D: 280 episodes each. Periodic target sync every",
          meta["config"]["dqn"]["target_sync_steps"], "updates.")
    print("Output:", DEST)
    if not args.run:
        print("Read-only preview. Use --run to start or resume.")
        return
    torch.set_num_threads(meta["threads"])
    run(sc, meta, baseline)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Repeat the same command to resume from the last saved checkpoint.")
        raise SystemExit(130)
