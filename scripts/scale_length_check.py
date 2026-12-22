"""Paired local / self-reset / FedAvg diagnostic. Run with --dry-run to preview."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from mcmfdrl.config import load_config
from mcmfdrl.env.scenario import Scenario, build_scenario
from mcmfdrl.env.vec_env import VECEnv
from mcmfdrl.train.diagnostic_checkpoint import restore_checkpoint, save_checkpoint
from mcmfdrl.train.diagnostics import (
    METHODS, DiagnosticObserver, compare_groups, fixed_probes, train_group,
)

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "mcmfdrl-diagnostics-v1"


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("shanghai", "synthetic_uniform"),
                        help="default: shanghai, using data/processed/scenarios.json")
    parser.add_argument("--scenario-id", help="default: 1000-03 unless selecting by shape")
    parser.add_argument("--area", type=int, help="side in metres, with --edges and --vehicles")
    parser.add_argument("--edges", type=int)
    parser.add_argument("--vehicles", type=int)
    parser.add_argument("--scenario-seed", type=int, help="synthetic only, default: 21")
    parser.add_argument("--seed", type=int, help="training seed, default: 7")
    parser.add_argument("--episodes", type=int, help="per method, default: 200")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--method", choices=("all", *METHODS), help="default: all three")
    group.add_argument("--both", dest="method", action="store_const", const="both",
                       help="only local and federated")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="default: cpu")
    parser.add_argument("--threads", type=int, help="PyTorch CPU threads, default: unchanged")
    parser.add_argument("--eval-every", type=int, help="extra evaluation interval, default: 20")
    parser.add_argument("--runtime-steps", type=int, help="default: training.steps_per_episode")
    parser.add_argument("--trace-runtime", action="store_true", default=None,
                        help="record per-step edge queues, actions and full recomputation errors")
    parser.add_argument("--checkpoint-every", type=int, help="default: 50 episodes")
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("--out", type=Path, help="new JSON path, defaults to a fresh results folder")
    paths.add_argument("--resume", type=Path, help="continue a diagnostic JSON with saved options")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate without training or writing")
    return parser


def settings(args: argparse.Namespace, cfg: dict, saved: dict | None = None) -> dict:
    options = {
        "source": "shanghai", "scenario_id": None, "area": None, "edges": None,
        "vehicles": None, "scenario_seed": None, "seed": 7, "episodes": 200,
        "method": "all", "device": "cpu", "threads": torch.get_num_threads(),
        "eval_every": 20, "runtime_steps": int(cfg["training"]["steps_per_episode"]),
        "checkpoint_every": 50, "trace_runtime": False,
    }
    if saved is not None:
        # Older v1 reports did not record runtime traces. Never mix modes on resume.
        saved = {"trace_runtime": False, **saved}
        options.update(saved)
    for key in options:
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    if options["device"] == "auto":
        options["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if options["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable, choose --device cpu or auto")
    if saved is not None and options != saved:
        raise ValueError("resume requires the original settings")
    for key in ("episodes", "eval_every", "runtime_steps", "checkpoint_every", "threads",
                "area", "edges", "vehicles"):
        if options[key] is not None and options[key] <= 0:
            raise ValueError(f"--{key.replace('_', '-')} must be positive")
    if options["seed"] < 0 or (options["scenario_seed"] or 0) < 0:
        raise ValueError("seeds must be non-negative")
    if cfg["training"]["federation_every"] < 1 or cfg["training"]["steps_per_episode"] < 1:
        raise ValueError("training period and step budget must be positive")
    shape = [options[k] is not None for k in ("area", "edges", "vehicles")]
    if any(shape) and not all(shape):
        raise ValueError("supply --area, --edges and --vehicles together")
    if options["source"] == "shanghai":
        if options["scenario_seed"] is not None:
            raise ValueError("Shanghai scenarios have a fixed seed in the manifest")
        if not any(shape) and options["scenario_id"] is None:
            options["scenario_id"] = "1000-03"
    else:
        if options["scenario_id"] is not None:
            raise ValueError("--scenario-id requires --source shanghai")
        if options["scenario_seed"] is None:
            options["scenario_seed"] = 21
        if not any(shape):
            first = cfg["scenarios"]["areas"][0]
            options.update(area=first["size_m"], edges=first["n_edges"],
                           vehicles=first["m_vehicles"])
    return options


def scenario_for(cfg: dict, opts: dict) -> Scenario:
    cfg["data"].update(source=opts["source"], scenario_id=opts["scenario_id"])
    cfg["training"]["episodes"] = opts["episodes"]
    cfg["runtime"]["max_iterations"] = opts["runtime_steps"]
    area = None
    if opts["area"] is not None:
        area = {"name": "synthetic", "size_m": opts["area"], "n_edges": opts["edges"],
                "m_vehicles": opts["vehicles"]}
    return build_scenario(cfg, area, seed=opts["scenario_seed"] or 0)


def scenario_info(sc: Scenario, cfg: dict) -> dict:
    # Include the actual arrays in the fingerprint, never in the JSON report.
    digest = hashlib.sha256()
    for key, value in vars(sc).items():
        digest.update(key.encode())
        digest.update(value.tobytes() if isinstance(value, np.ndarray) else repr(value).encode())
    return {
        "name": sc.name, "size_m": sc.size_m, "n_edges": sc.n_edges,
        "m_vehicles": sc.m_vehicles, "c": sc.c, "sha256": digest.hexdigest(),
        "T_all_local": float(VECEnv(sc, cfg).t_i.mean()),
    }


def git_info() -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _csv(report: dict) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    runtime_fields = (
        "peak_edge_utilisation", "peak_edge", "peak_step", "wait_at_peak_s",
        "max_T_increase", "max_T_increase_step", "max_T_abs_error",
        "max_vehicle_abs_error", "rejected",
    ) if report["settings"].get("trace_runtime") else ()
    writer.writerow([
        "method", "episode", "T_train", "loss", "epsilon_mean", "T_pre", "T_eval",
        "delta_T", "iterations_pre", "iterations", "stop_pre", "stop_reason",
        "repeats_pre", "repeats", "q_cv_pre", "q_cv", "same_input_std_pre",
        "same_input_std", "disagreement_pre", "disagreement", "action_change_rate",
        "mean_parameter_change_l2", "selected", "rejected", "rejection_rate",
        "reward_gap_mae", "reward_gap_max", "peak_edge_utilisation",
        *(f"runtime_{key}{suffix}" for suffix in ("_pre", "") for key in runtime_fields),
    ])
    for method, history in report["histories"].items():
        for ev in history["evaluations"]:
            row = history["episodes"][ev["episode"] - 1]
            pre = ev.get("pre", {})
            q, prior = ev["q"], pre.get("q", {})
            writer.writerow([
                method, ev["episode"], row["T_train"], row["loss"], np.mean(row["epsilon"]),
                pre.get("T_eval"), ev["T_eval"], ev.get("delta_T"), pre.get("iterations"),
                ev["iterations"], pre.get("stop_reason"), ev["stop_reason"],
                pre.get("repeated_plan_count"), ev["repeated_plan_count"], prior.get("cv"),
                q["cv"], prior.get("same_input_std"), q["same_input_std"],
                prior.get("action_disagreement_rate"), q["action_disagreement_rate"],
                ev.get("action_change_rate"), ev.get("mean_parameter_change_l2"),
                row["selected"], row["rejected"], row["rejection_rate"], row["reward_gap_mae"],
                row["reward_gap_max"], row["peak_edge_utilisation"],
                *(event["runtime_trace"]["summary"][key] if event else None
                  for event in (pre, ev) for key in runtime_fields),
            ])
    return stream.getvalue()


def _replace_text(path: Path, payload: str) -> None:
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(payload, encoding="utf-8", newline="")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_csv(path: Path, report: dict) -> None:
    try:
        _replace_text(path.with_suffix(".csv"), _csv(report))
    except PermissionError:
        # Excel commonly locks the CSV on Windows. JSON stays authoritative.
        print("CSV is locked. JSON is up to date. Close the CSV before the next save "
              "or use --resume after completion to refresh it.",
              flush=True)


def save_report(path: Path, report: dict) -> None:
    report["comparison"] = compare_groups(report["histories"], report["settings"]["episodes"])
    _replace_text(path, json.dumps(report, allow_nan=False, ensure_ascii=False))
    write_csv(path, report)


def run_groups(sc: Scenario, cfg: dict, report: dict, path: Path, methods: tuple[str, ...]) -> None:
    opts = report["settings"]
    episodes, interval = opts["episodes"], opts["checkpoint_every"]
    checkpoint = path.with_suffix(".pt")
    probes = fixed_probes(sc, cfg)
    histories = report["histories"]
    start = time.perf_counter()
    initial_time = report["walltime_seconds"]
    count = 0
    for i, method in enumerate(methods):
        history = histories.setdefault(method, {"episodes": [], "evaluations": [], "seconds": 0.0})
        if len(history["episodes"]) == episodes:
            print(f"[{method}] already complete", flush=True)
            continue
        print(f"[{method}] start seed={opts['seed']} episodes={episodes}", flush=True)
        group_start = last_log = time.perf_counter()
        group_time = history["seconds"]

        def progress(observer: DiagnosticObserver, episode: int, row: dict | None) -> None:
            nonlocal count, last_log
            count += 1
            now = time.perf_counter()
            elapsed = now - start
            history["seconds"] = group_time + now - group_start
            report["walltime_seconds"] = initial_time + elapsed
            persist = row is not None or episode == 1 or episode % interval == 0
            if persist or now - last_log >= 20 or count == 50:
                last_log = now
                remaining = episodes - episode + (len(methods) - i - 1) * episodes
                info = f"T_train={history['episodes'][-1]['T_train']:.4f}"
                if row is not None:
                    if "pre" in row:
                        info += f" T_pre={row['pre']['T_eval']:.4f} delta_T={row['delta_T']:+.4f}"
                    info += (f" T_eval={row['T_eval']:.4f} iters={row['iterations']}"
                             f" stop={row['stop_reason']} repeats={row['repeated_plan_count']}")
                    if "runtime_trace" in row:
                        peak = row["runtime_trace"]["summary"]
                        info += (f" runtime_peak={peak['peak_edge_utilisation']:.4%}"
                                 f" edge={peak['peak_edge']} step={peak['peak_step']}"
                                 f" wait={peak['wait_at_peak_s']:.6f}s"
                                 f" max_T_err={peak['max_T_abs_error']:.2e}"
                                 f" runtime_rejected={peak['rejected']}")
                        if peak["max_T_increase_step"] is not None:
                            info += (f" max_jump={peak['max_T_increase']:.4f}"
                                     f" jump_step={peak['max_T_increase_step']}")
                eta = remaining * elapsed / count
                print(f"[{method}] {episode}/{episodes} {info} elapsed={elapsed:.0f}s "
                      f"ETA_all={eta:.0f}s", flush=True)
                if count == 50:
                    hours = elapsed * len(methods) * episodes / count / 3600
                    print(f"50-episode timing on {opts['device']}: {elapsed / count:.2f}s/episode, "
                          f"estimated full run={hours:.2f}h", flush=True)
            if persist:
                save_report(path, report)
                if episode % interval == 0 and episode < episodes:
                    save_checkpoint(checkpoint, report["run_id"], method, episode,
                                    observer.agents, observer.order_rng)
                    print(f"[{method}] checkpoint={episode}", flush=True)

        restore = None
        if history["episodes"]:
            restore = partial(restore_checkpoint, checkpoint, report["run_id"], method, history)
        observer = DiagnosticObserver(
            sc, cfg, episodes, opts["eval_every"], opts["runtime_steps"], probes, history,
            restore=restore, progress=progress, trace_runtime=opts.get("trace_runtime", False),
        )
        train_group(method, observer, opts["seed"], opts["device"])
        del observer
    report["walltime_seconds"] = initial_time + time.perf_counter() - start
    report["complete"] = True
    save_report(path, report)


def main(argv: list[str] | None = None) -> int:
    parser = arguments()
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    now = datetime.now(timezone.utc)
    path = args.out or args.resume or (
        ROOT / "results" / now.strftime("diagnostics_%Y%m%d_%H%M%S_%f") / "diagnostics.json"
    )
    path = path.absolute()
    cfg = load_config()
    try:
        if path.suffix.lower() != ".json":
            raise ValueError("output must be a .json path")
        report = None
        if args.resume:
            report = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(report, dict) or report.get("format") != FORMAT:
                raise ValueError("expected a scale_length_check diagnostic JSON")
        else:
            for candidate in (path, path.with_suffix(".csv"), path.with_suffix(".pt")):
                if candidate.exists():
                    raise ValueError(f"refusing to overwrite {candidate}. Choose a new --out")
        opts = settings(args, cfg, report["settings"] if report else None)
        sc = scenario_for(cfg, opts)
        meta = scenario_info(sc, cfg)
        if report and (report["config"] != cfg or report["scenario"] != meta):
            raise ValueError("scenario or configuration changed since the original run")
    except (FileNotFoundError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    if opts["method"] == "all":
        methods = METHODS
    elif opts["method"] == "both":
        methods = ("local", "federated")
    else:
        methods = (opts["method"],)
    print(f"source={opts['source']} scenario={sc.name} N={sc.n_edges} M={sc.m_vehicles} "
          f"T_all_local={meta['T_all_local']:.6f}s", flush=True)
    print(f"methods={','.join(methods)} seed={opts['seed']} episodes={opts['episodes']} "
          f"device={opts['device']} threads={opts['threads']} "
          f"K={cfg['training']['federation_every']} eval_every={opts['eval_every']} "
          f"runtime_steps={opts['runtime_steps']} checkpoint_every={opts['checkpoint_every']}",
          flush=True)
    if opts["trace_runtime"]:
        print("trace_runtime=True (per-step queues, actions, full recomputation)", flush=True)
    print(f"output={path}", flush=True)
    if args.dry_run:
        print("DRY RUN: no training, no files written.")
        return 0
    if report and report["complete"]:
        write_csv(path, report)
        print("Already complete.", report["comparison"])
        return 0
    if report is None:
        report = {
            "format": FORMAT, "run_id": uuid4().hex, "created_utc": now.isoformat(),
            "settings": opts, "config": cfg, "scenario": meta, "git": git_info(),
            "command": subprocess.list2cmdline(
                ["python", "-m", "scripts.scale_length_check", *argv]
            ),
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                         "torch": str(torch.__version__), "cuda": torch.version.cuda},
            "gpu": torch.cuda.get_device_name() if opts["device"] == "cuda" else None,
            "histories": {}, "complete": False, "walltime_seconds": 0.0,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        # Reserve the name before starting a potentially long experiment.
        path.touch(exist_ok=False)
        save_report(path, report)
    old_threads = torch.get_num_threads()
    try:
        if opts["threads"] != old_threads:
            torch.set_num_threads(opts["threads"])
        run_groups(sc, cfg, report, path, methods)
    except KeyboardInterrupt:
        print(f'\nInterrupted. Resume with python -m scripts.scale_length_check --resume "{path}"',
              flush=True)
        return 130
    finally:
        if torch.get_num_threads() != old_threads:
            torch.set_num_threads(old_threads)
    print("Done. Positive differences mean higher response time (seconds).", flush=True)
    print(json.dumps(report["comparison"], indent=2), flush=True)
    print(f"JSON={path}\nCSV={path.with_suffix('.csv')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
