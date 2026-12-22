"""Standalone research comparison. Default is read-only preview. --run starts or resumes."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

import numpy as np
import torch
from mcmfdrl.config import load_config
from mcmfdrl.env.vec_env import VECEnv
from mcmfdrl.models.qnet import QNet
from mcmfdrl.runtime.decision import run_runtime_loop
from mcmfdrl.train.local import _policy, build_agents, train
from mcmfdrl.train.federated import fedavg, make_federator
from mcmfdrl.train.diagnostic_checkpoint import restore_checkpoint, save_checkpoint
from mcmfdrl.train.runtime_trace import RuntimeTrace
from scripts.scale_length_check import scenario_for, scenario_info, _replace_text

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results" / "diagnostics_1500-03_seed7_ep500" / "diagnostics.json"
REF = ROOT / "results" / "diagnostics_1500-03_seed7_ep280_runtime" / "diagnostics.json"
DEST = ROOT / "results" / "ablation_1500-03_seed7_ep280"
CAP, KEEP = 0.90, 0.50
LABELS = ("local", "fedavg", "fedavg_cap", "soft", "soft_cap")


class LimitedEnv(VECEnv):
    """Mask additions at selection and again during sequential execution.

    No change to physical service rates, queue calculation, observations or training.
    """
    def legal_actions(self, i):
        mask = super().legal_actions(i)
        edges = self.sc.conn[i]
        mask[::2] &= self.w_e[edges] + self.theta[i] <= CAP * self.cap[edges] + 1e-12
        return mask


def evaluate(sc, cfg, agents, limited):
    env = (LimitedEnv if limited else VECEnv)(sc, cfg)
    times, seen = [], {}
    repeats = 0
    trace = RuntimeTrace()

    def observe(e, requests):
        nonlocal repeats
        plan = np.rint(e.plan / e.theta[:, None]).astype(np.int64).tobytes()
        if plan in seen:
            repeats += 1
        seen[plan] = len(times)
        times.append(float(e.t_i.mean()))
        trace.record(e, requests, times[-1])

    _, t, steps = run_runtime_loop(
        env, _policy(agents), cfg["runtime"]["threshold_tau"],
        cfg["runtime"]["max_iterations"], on_plan=observe,
    )
    result = trace.report(env, times)
    if limited and result["summary"]["peak_edge_utilisation"] > CAP + 1e-10:
        raise RuntimeError("runtime utilisation exceeded cap")
    return dict(T_eval=t, iterations=steps, T_by_step=times, runtime_trace=result,
                repeated_plan_count=repeats, offload_fraction=float(1-(env.plan[:, 0]/sc.lam).mean()))


def soft_average(agents):
    # Compute once before writing back. Preserve the original target sync and Adam reset.
    center = fedavg(agents)
    for agent in agents:
        local = agent.get_parameters()
        agent.set_parameters({k: KEEP * value + (1 - KEEP) * center[k]
                              for k, value in local.items()})


def sources():
    ref, old = (json.loads(path.read_bytes()) for path in (REF, OLD))
    opts = ref["settings"]
    for report, total in ((ref, 280), (old, 500)):
        s = report["settings"]
        expected = (True, "shanghai", "1500-03", 7, total, "cpu", 24, 25)
        if (report["complete"], s["source"], s["scenario_id"], s["seed"], s["episodes"],
                s["device"], s["threads"], s["runtime_steps"]) != expected:
            raise ValueError("Unexpected baseline settings")
        cfg = load_config()
        sc = scenario_for(cfg, s)
        if report["config"] != cfg or scenario_info(sc, cfg) != report["scenario"]:
            raise ValueError("Scenario or configuration changed")
    if ref["scenario"] != old["scenario"]:
        raise ValueError("Baseline scenario mismatch")
    def events(report, method):
        return {v["episode"]: v for v in report["histories"][method]["evaluations"]}
    b = events(ref, "federated")
    prev = events(old, "federated")
    a = events(old, "local")
    if sorted(b) != list(range(10, 281, 10)) or any(
            b[i]["T_by_step"] != prev[i]["T_by_step"] or i not in a for i in b):
        raise ValueError("Reference episodes are missing or different")
    cfg = ref["config"]
    sc = scenario_for(cfg, opts)
    meta = dict(format="paired-v1", reference_run=ref["run_id"], local_run=old["run_id"],
                scenario=ref["scenario"], config=cfg, settings=opts, runtime_cap=CAP,
                retain_local=KEEP, torch=str(torch.__version__), numpy=np.__version__,
                script_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return sc, meta, a, b


def replay(sc, meta, local, original):
    cp = torch.load(REF.with_suffix(".pt"), weights_only=True, map_location="cpu")
    if cp["run_id"] != meta["reference_run"] or cp["method"] != "federated":
        raise ValueError("Reference checkpoint does not match")
    cfg = meta["config"]
    class Snapshot:
        def __init__(self, state):
            self.model = QNet(5*sc.c+3, 2*sc.c, tuple(cfg["dqn"]["hidden"]))
            self.model.load_state_dict(state["online"])
            self.model.eval()

        @torch.inference_mode()
        def q_values(self, state):
            return self.model(torch.as_tensor(state)[None, :]).numpy()[0]
    agents = [Snapshot(saved) for saved in cp["agents"]]
    ep = cp["episode"]
    plain, capped = (evaluate(sc, cfg, agents, cap) for cap in (False, True))
    if plain["T_by_step"] != original[ep]["T_by_step"]:
        raise ValueError("Stored model no longer reproduces the original trajectory")
    print("Read-only checkpoint", ep, "original trajectory verified. Local:", local[ep]["T_eval"])
    for name, ev in (("FedAvg", plain), ("FedAvg + cap", capped)):
        print(name, "T_eval", ev["T_eval"], "offload", ev["offload_fraction"],
              "repeats", ev["repeated_plan_count"], ev["runtime_trace"]["summary"])


def export(report, local):
    rows = {}
    for group, history in report["histories"].items():
        for ev in history["evaluations"]:
            ep = ev["episode"]
            row = rows.setdefault(ep, {"episode": ep, "local": local[ep]["T_eval"]})
            for key in (group, group + "_cap"):
                record = ev[key]
                row[key] = record["T_eval"]
                row[key+"_peak"] = record["runtime_trace"]["summary"]["peak_edge_utilisation"]
                row[key+"_repeats"] = record["repeated_plan_count"]
                row[key+"_offload"] = record["offload_fraction"]
    header = ["episode", *LABELS] + [k+s for k in LABELS[1:]
                                     for s in ("_peak", "_repeats", "_offload")]
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=header)
    writer.writeheader()
    writer.writerows(rows[i] for i in sorted(rows))
    try:
        _replace_text(DEST/"comparison.csv", buf.getvalue())
    except PermissionError:
        print("Close comparison.csv and run again to refresh CSV. JSON has been saved.")
    if report["complete"]:
        for k in LABELS:
            times = [rows[i][k] for i in sorted(rows)]
            print(f"{k:12s} mean={np.mean(times):.5f}s last10={np.mean(times[-10:]):.5f}s "
                  f"final={times[-1]:.5f}s worst={max(times):.5f}s")


def persist(report, local):
    _replace_text(DEST/"comparison.json", json.dumps(report, allow_nan=False))
    export(report, local)


class Observer:
    def __init__(self, sc, report, group, local, original):
        self.sc, self.report, self.group = sc, report, group
        self.local, self.original = local, original
        self.cfg = report["meta"]["config"]
        self.hist = report["histories"].setdefault(group, {"episodes": [], "evaluations": []})
        self.model_path = DEST / (group + ".pt")
        self.start = time.perf_counter()

    def on_start(self, agents, order_rng):
        self.agents, self.rng = agents, order_rng
        if self.hist["episodes"]:
            restore_checkpoint(self.model_path, self.report["run_id"], self.group,
                               self.hist, agents, order_rng)
        self.completed = len(self.hist["episodes"])
        return self.completed

    def on_step(self, *args):
        pass

    def before_aggregate(self, episode):
        pass

    def after_episode(self, episode, t_train, loss):
        self.hist["episodes"].append(dict(episode=episode, T_train=t_train, loss=loss))
        total = self.cfg["training"]["episodes"]
        if episode == 1 or episode % 5 == 0:
            elapsed = time.perf_counter()-self.start
            eta = (total-episode)*elapsed/(episode-self.completed)
            print(f"[{self.group}] {episode}/{total} T_train={t_train:.5f} "
                  f"ETA_group={eta:.0f}s", flush=True)
        if episode % self.cfg["training"]["federation_every"] and episode != total:
            return
        plain = evaluate(self.sc, self.cfg, self.agents, False)
        if self.group == "fedavg" and plain["T_by_step"] != self.original[episode]["T_by_step"]:
            raise RuntimeError(f"Original FedAvg trajectory mismatch at {episode}. Check versions and CPU settings.")
        capped = evaluate(self.sc, self.cfg, self.agents, True)
        row = {"episode": episode, self.group: plain, self.group+"_cap": capped}
        self.hist["evaluations"].append(row)
        print(f"  local={self.local[episode]['T_eval']:.5f} plain={plain['T_eval']:.5f} "
              f"cap90={capped['T_eval']:.5f}", flush=True)
        persist(self.report, self.local)
        if episode < total:
            save_checkpoint(self.model_path, self.report["run_id"], self.group,
                            episode, self.agents, self.rng)


def run(sc, meta, local, original):
    path = DEST/"comparison.json"
    if path.exists():
        report = json.loads(path.read_bytes())
        if report["meta"] != meta:
            raise ValueError("Existing output settings differ. No files changed.")
        if report["complete"]:
            print("Already complete.")
            export(report, local)
            return
    else:
        DEST.mkdir(exist_ok=False)
        report = dict(meta=meta, run_id=uuid4().hex, histories={}, complete=False)
        persist(report, local)
    cfg = meta["config"]
    total, seed = cfg["training"]["episodes"], meta["settings"]["seed"]
    for group in ("fedavg", "soft"):
        obs = Observer(sc, report, group, local, original)
        if len(obs.hist["episodes"]) == total:
            del obs
            continue
        print(f"Starting {group} with paired evaluations, CPU, {total} episodes", flush=True)
        agents = build_agents(sc, cfg, device="cpu", seed=seed)
        aggregate = make_federator(agents) if group == "fedavg" else lambda: soft_average(agents)
        train(sc, cfg, agents=agents, episodes=total, seed=seed, device="cpu",
              eval_every=0, verbose=False, observer=obs, aggregate=aggregate,
              federate_every=cfg["training"]["federation_every"])
        del obs, aggregate, agents
    report["complete"] = True
    persist(report, local)
    print("Done.", path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="start or resume the comparison")
    mode.add_argument("--replay", action="store_true", help="only evaluate the saved checkpoint")
    args = parser.parse_args()
    sc, meta, local, original = sources()
    torch.set_num_threads(meta["settings"]["threads"])
    print("Shanghai 1500-03, seed 7, 45 vehicles. Local baseline validated.")
    print("Two training runs x 280 episodes. Paired runtime cap=90%, soft local share=50%.")
    print("Output:", DEST)
    if args.run:
        run(sc, meta, local, original)
    elif args.replay:
        replay(sc, meta, local, original)
    else:
        print("Preview only. No training or writes. Use --run to start or resume.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Run the same command to resume from the last saved checkpoint.")
        sys.exit(130)
