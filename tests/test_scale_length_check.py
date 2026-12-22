"""Small synthetic checks. Never read the user's data or write real experiment results."""

from __future__ import annotations

import copy
import csv
import json
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mcmfdrl.config import load_config
from mcmfdrl.env.scenario import build_scenario
from mcmfdrl.env.vec_env import VECEnv
from mcmfdrl.runtime.decision import run_runtime_loop
from mcmfdrl.train import diagnostics as diag
from mcmfdrl.train.federated import train_federated
from mcmfdrl.train.local import _policy, build_agents, train
from scripts import scale_length_check as cli

AREA = {"name": "tiny", "size_m": 500, "n_edges": 2, "m_vehicles": 2}


@pytest.fixture
def cfg():
    config = load_config()
    config["data"].update(source="synthetic_uniform", scenario_id=None)
    config["scenarios"]["connected_edges"] = 1
    config["dqn"].update(hidden=[8], batch_size=2, replay_capacity=5, target_sync_steps=4)
    config["training"].update(steps_per_episode=3, federation_every=2)
    return config


@pytest.fixture
def sc(cfg):
    return build_scenario(cfg, AREA, seed=1)


def observer(sc, cfg, episodes=5):
    return diag.DiagnosticObserver(
        sc, cfg, episodes, 3, 3, diag.fixed_probes(sc, cfg),
        {"episodes": [], "evaluations": []},
    )


@pytest.mark.parametrize("method,baseline", [("local", train), ("federated", train_federated)])
def test_diagnostics_preserve_training_and_eval(method, baseline, cfg, sc):
    reference = baseline(sc, cfg, episodes=5, seed=7, eval_every=1, verbose=False)
    obs = observer(sc, cfg)
    actual = diag.train_group(method, obs, 7, "cpu")
    assert reference["T_train"] == actual["T_train"]
    assert reference["loss"] == actual["loss"]
    assert reference["federated_episodes"] == actual["federated_episodes"]
    for a, b in zip(reference["agents"], actual["agents"], strict=True):
        assert a.steps == b.steps
        for name in ("online", "target"):
            for expected, got in zip(getattr(a, name).parameters(), getattr(b, name).parameters()):
                assert torch.equal(expected, got)
        assert a._rng.bit_generator.state == b._rng.bit_generator.state
        assert a.buffer._rng.bit_generator.state == b.buffer._rng.bit_generator.state
    rows = obs.history["evaluations"]
    assert [r["episode"] for r in rows] == [2, 3, 4, 5]
    assert [r["T_eval"] for r in rows] == [reference["T_eval"][i] for i in (1, 2, 3, 4)]
    assert [r["episode"] for r in rows if "pre" in r] == (
        [2, 4] if method == "federated" else []
    )
    if method == "federated":
        assert rows[0]["mean_parameter_change_l2"] > 0
        assert rows[0]["pre"]["q"]["same_input_std"] > 0
        assert rows[0]["q"]["same_input_std"] == 0
        assert rows[0]["q"]["action_disagreement_rate"] == 0


def test_local_reset_has_only_broadcast_side_effects(cfg, sc):
    obs = observer(sc, cfg, episodes=2)
    actual = diag.train_group("local_reset", obs, 7, "cpu")
    expected = train(sc, cfg, episodes=2, seed=7, eval_every=0, verbose=False)
    row, = obs.history["evaluations"]
    assert row["T_eval"] == row["pre"]["T_eval"]
    assert row["q"] == row["pre"]["q"]
    assert row["action_change_rate"] == row["mean_parameter_change_l2"] == row["delta_T"] == 0
    assert row["q"]["same_input_std"] > 0
    for a, b in zip(actual["agents"], expected["agents"]):
        assert a.steps == b.steps > 0
        assert not a.optimizer.state and b.optimizer.state
        assert len(a.buffer) == len(b.buffer) == cfg["dqn"]["replay_capacity"]
        np.testing.assert_array_equal(a.buffer.states, b.buffer.states)
        for v, target, ref in zip(
            a.online.parameters(), a.target.parameters(), b.online.parameters()
        ):
            assert torch.equal(v, target) and torch.equal(v, ref)


def test_probe_states_are_shared_masked_and_include_stop(cfg, sc):
    states, masks = diag.fixed_probes(sc, cfg)
    assert states.shape == (4 * sc.m_vehicles, 5 * sc.c + 3)
    np.testing.assert_allclose(states[::sc.m_vehicles, -1], [0, 0.24, 0.48, 0.72])
    assert not masks[:sc.m_vehicles, 1].any()
    agents = build_agents(sc, cfg, seed=5)
    # Both prefer action zero. Only the second network crosses the stopping threshold.
    with torch.no_grad():
        for i, agent in enumerate(agents):
            for param in agent.online.parameters():
                param.zero_()
            agent.online.net[-1].bias.copy_(torch.tensor([float(i), -1.0]))
    reading = diag.measure(sc, cfg, agents, (states, masks), 3)
    q = reading.metrics["q"]
    assert q["agent_mean"] == pytest.approx([-6 / 14, 2 / 14])
    assert q["mean_range"] == pytest.approx(8 / 14)
    assert q["action_disagreement_rate"] == 1.0
    assert (reading.decisions[0] == -1).all()
    assert (reading.decisions[1] == 0).all()
    assert q["same_input_std"] == pytest.approx(4 / 14)
    json.dumps(reading.metrics, allow_nan=False)


class FixedPolicy:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)
        self.calls = 0

    def q_values(self, state):
        self.calls += 1
        return self.values


def test_runtime_stops_do_not_create_spurious_cycles(cfg, sc):
    agents = [FixedPolicy([0, 99]) for _ in range(sc.m_vehicles)]
    stats = diag.runtime_diagnostics(sc, cfg, agents, 4)
    assert stats["iterations"] == stats["repeated_plan_count"] == 0
    assert stats["stop_reason"] == "below_tau"
    assert stats["max_legal_q"] == [[0.0, 0.0]]
    assert stats["T_by_step"] == [stats["T_eval"]]
    cfg["tasks"]["adjustment_ratio"] = 2.0
    stats = diag.runtime_diagnostics(sc, cfg, agents, 4)
    assert stats["stop_reason"] == "no_legal_actions"
    assert stats["max_legal_q"] == [[None, None]]
    real_agents = build_agents(sc, cfg)
    reading = diag.measure(sc, cfg, real_agents, diag.fixed_probes(sc, cfg), 4)
    assert reading.metrics["q"]["cv"] is None
    json.dumps(reading.metrics, allow_nan=False)


def test_runtime_counts_final_repeat_without_stopping_or_double_execution(cfg, sc):
    agents = [FixedPolicy([1, 2]) for _ in range(sc.m_vehicles)]
    stats = diag.runtime_diagnostics(sc, cfg, agents, 4)
    assert all(agent.calls == 4 for agent in agents)
    assert stats["stop_reason"] == "max_iterations"
    assert stats["iterations"] == 4
    assert len(stats["T_by_step"]) == 5
    assert stats["first_repeat_period"] == stats["first_repeat_iteration"] == 2
    assert stats["repeated_plan_count"] == 3
    expected = run_runtime_loop(VECEnv(sc, cfg), _policy(agents), 0.03, 4)
    assert stats["T_eval"] == expected[1]
    with pytest.raises(FloatingPointError, match="non-finite"):
        diag.runtime_diagnostics(sc, cfg, [FixedPolicy([np.nan, 0])] * 2, 3)


@pytest.mark.parametrize("ratio,stop", [(0.04, "below_tau"), (2.0, "no_legal_actions")])
def test_trace_includes_only_reset_when_nobody_moves(cfg, sc, ratio, stop):
    cfg["tasks"]["adjustment_ratio"] = ratio
    agents = [FixedPolicy([0, 0]) for _ in range(sc.m_vehicles)]
    stats = diag.runtime_diagnostics(sc, cfg, agents, 4, trace_runtime=True)
    assert stats["stop_reason"] == stop and stats["iterations"] == 0
    trace = stats["runtime_trace"]
    initial, = trace["steps"]
    assert initial["step"] == 0 and "requested_actions" not in initial
    assert initial["edge_wait_s"] == initial["edge_load"] == [0.0, 0.0]
    assert initial["T_full"] == stats["T_eval"]
    assert trace["summary"]["max_T_increase"] == 0
    assert trace["summary"]["max_T_increase_step"] is None
    json.dumps(stats, allow_nan=False)


def test_trace_measures_queue_and_conflict_even_with_zero_rewards(cfg, sc, monkeypatch):
    # Only the first of two initially legal requests fits on edge 1.
    mu = 0.0281
    sc = replace(sc, conn=np.ones_like(sc.conn), n_proc=1, mu_e=np.array([1.0, mu]))
    original = VECEnv.step

    def zero_rewards(env, actions):
        states, rewards, info = original(env, actions)
        return states, np.zeros_like(rewards), info

    monkeypatch.setattr(VECEnv, "step", zero_rewards)
    agents = [FixedPolicy([1, 0]) for _ in range(sc.m_vehicles)]
    stats = diag.runtime_diagnostics(sc, cfg, agents, 5, trace_runtime=True)
    assert stats["iterations"] == 1 and stats["stop_reason"] == "below_tau"
    assert len(stats["max_legal_q"]) == 2
    trace = stats["runtime_trace"]
    initial, moved = trace["steps"]
    assert initial["edge_load"] == [0.0, 0.0]
    assert moved["requested_actions"] == [0, 0] and moved["requested_edges"] == [1, 1]
    assert moved["executed_actions"] == [0, -1] and moved["executed_edges"] == [1, -1]
    assert moved["rejected_vehicles"] == [1]
    load = trace["theta"][0]
    assert trace["edge_capacity"] == [1.0, mu]
    assert moved["edge_load"] == [0.0, load]
    assert moved["edge_utilisation"] == pytest.approx([0.0, load / mu])
    response = 1.0 / (mu - load)
    assert moved["edge_wait_s"] == pytest.approx([0.0, response - 1.0 / mu])
    assert moved["edge_response_s"] == pytest.approx([1.0, response])
    peak = trace["summary"]
    assert peak["rejected"] == 1 and peak["peak_edge"] == peak["peak_step"] == 1
    assert peak["peak_edge_utilisation"] == pytest.approx(load / mu)
    assert peak["wait_at_peak_s"] == moved["edge_wait_s"][1]
    assert peak["max_T_increase_step"] == 1
    assert peak["max_T_increase"] == stats["T_eval"] - initial["T_full"] > 0
    assert peak["max_T_abs_error"] < 1e-10
    assert peak["max_vehicle_abs_error"] < 1e-10


def test_trace_follows_real_slots_through_cap_and_leaves_decisions_unchanged(cfg):
    cfg["scenarios"]["connected_edges"] = 2
    sc = build_scenario(cfg, AREA, seed=1)
    agents = [FixedPolicy([0, 0, 1, 2]), FixedPolicy([0, 0, 0, 0])]
    stats = diag.runtime_diagnostics(sc, cfg, agents, 4, trace_runtime=True)
    assert [a.calls for a in agents] == [4, 4]
    trace = stats.pop("runtime_trace")
    assert stats == diag.runtime_diagnostics(sc, cfg, agents, 4)
    assert stats["stop_reason"] == "max_iterations"
    assert [s["step"] for s in trace["steps"]] == list(range(5))
    assert trace["summary"]["peak_step"] == 1
    for index, (step, t) in enumerate(zip(trace["steps"], stats["T_by_step"], strict=True)):
        assert step["T_full"] == pytest.approx(t)
        assert np.mean(step["vehicle_T"]) == pytest.approx(t)
        if index:
            assert step["executed_actions"] == [2 if index % 2 else 3, -1]
            assert step["executed_edges"] == [sc.conn[0, 1], -1]
            assert step["rejected_vehicles"] == []
    assert trace["steps"][-1]["edge_load"] == [0.0, 0.0]


def test_trace_exposes_recompute_discrepancies_without_correcting_the_rollout(cfg, sc, monkeypatch):
    calls = []
    original = VECEnv.full_response_time

    def with_drift(env):
        calls.append(1)
        t, individual = original(env)
        if len(calls) == 2:
            return t + 0.25, individual + np.array([1.0, -0.5])
        return t, individual

    monkeypatch.setattr(VECEnv, "full_response_time", with_drift)
    agents = [FixedPolicy([1, 0]) for _ in range(sc.m_vehicles)]
    reference = diag.runtime_diagnostics(sc, cfg, agents, 3)
    assert not calls
    stats = diag.runtime_diagnostics(sc, cfg, agents, 3, trace_runtime=True)
    trace = stats.pop("runtime_trace")
    assert len(calls) == 4 and stats == reference
    assert trace["steps"][1]["T_abs_error"] == pytest.approx(0.25)
    assert trace["summary"]["max_T_abs_error"] == pytest.approx(0.25)
    assert trace["summary"]["max_vehicle_abs_error"] == pytest.approx(1.0)


def test_execution_distinguishes_zero_reward_and_order_conflict(cfg, sc):
    # Both requests are legal up front. Only one fits on this shared edge.
    sc = replace(sc, conn=np.zeros_like(sc.conn), n_proc=1, mu_e=np.array([0.04, 1.0]))
    env = VECEnv(sc, cfg)
    assert env.legal_actions(0)[0] and env.legal_actions(1)[0]
    states, previous = env.state(), env.t_i.copy()
    actions = np.array([0, 0])
    env.step(actions, order=[1, 0])
    counter = diag.Execution()
    counter.observe(env, states, actions, np.zeros(2), previous)
    assert counter.selected == 2 and counter.rejected == 1
    assert counter.summary()["rejection_rate"] == 0.5
    assert counter.summary()["reward_gap_mae"] == pytest.approx(np.abs(previous - env.t_i).mean())
    assert counter.peak_utilisation == pytest.approx(0.7)
    assert diag.Execution().summary()["rejection_rate"] is None



@pytest.fixture
def tiny_cli(cfg, monkeypatch):
    monkeypatch.setattr(cli, "load_config", lambda: copy.deepcopy(cfg))
    return ["--source", "synthetic_uniform", "--area", "500", "--edges", "2",
            "--vehicles", "2", "--scenario-seed", "1", "--episodes", "5",
            "--eval-every", "3", "--checkpoint-every", "2", "--threads", "1"]


def test_dry_run_skips_training_and_writes(tiny_cli, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "train_group", lambda *args: pytest.fail("unexpected training"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    out = tmp_path / "uncreated" / "demo.json"
    assert cli.main(tiny_cli + ["--dry-run", "--out", str(out), "--both", "--device", "auto"]) == 0
    text = capsys.readouterr().out
    assert "device=cuda" in text
    assert "methods=local,federated" in text and "runtime_steps=3" in text
    assert not out.parent.exists()


def test_trace_preview_and_legacy_resume_settings(tiny_cli, cfg, tmp_path, capsys):
    out = tmp_path / "preview" / "demo.json"
    assert cli.main(tiny_cli + ["--trace-runtime", "--dry-run", "--out", str(out)]) == 0
    assert "trace_runtime=True" in capsys.readouterr().out and not out.parent.exists()
    parser = cli.arguments()
    saved = cli.settings(parser.parse_args(tiny_cli), cfg)
    assert saved.pop("trace_runtime") is False
    assert cli.settings(parser.parse_args([]), cfg, saved)["trace_runtime"] is False
    with pytest.raises(ValueError, match="original settings"):
        cli.settings(parser.parse_args(["--trace-runtime"]), cfg, saved)
    assert "trace_runtime" not in saved


def test_traced_resume_preserves_pre_post_and_csv(tiny_cli, tmp_path, monkeypatch, capsys):
    original, traced = tmp_path / "plain.json", tmp_path / "traced.json"
    args = tiny_cli + ["--method", "federated"]
    assert cli.main(args + ["--out", str(original)]) == 0
    plain = json.loads(original.read_bytes())
    assert "runtime_" not in original.with_suffix(".csv").read_text(encoding="utf-8")
    save = cli.save_report

    def interrupt(path, report):
        save(path, report)
        history = report["histories"].get("federated")
        if history and len(history["episodes"]) == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "save_report", interrupt)
    assert cli.main(args + ["--out", str(traced), "--trace-runtime"]) == 130
    monkeypatch.setattr(cli, "save_report", save)
    assert cli.main(["--resume", str(traced)]) == 0
    assert "runtime_peak=" in capsys.readouterr().out
    report = json.loads(traced.read_bytes())
    assert report["complete"] and report["settings"]["trace_runtime"]
    assert report["comparison"] == plain["comparison"]
    history = report["histories"]["federated"]
    other = plain["histories"]["federated"]
    assert history["episodes"] == other["episodes"]
    with traced.with_suffix(".csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for ev, row in zip(history["evaluations"], rows, strict=True):
        assert int(row["episode"]) == ev["episode"]
        assert float(row["peak_edge_utilisation"]) == (
            history["episodes"][ev["episode"] - 1]["peak_edge_utilisation"]
        )
        for item, suffix in ((ev, ""), (ev.get("pre"), "_pre")):
            if item is None:
                assert row["runtime_peak_edge_utilisation_pre"] == ""
                continue
            trace = item.pop("runtime_trace")
            assert len(trace["steps"]) == item["iterations"] + 1 == len(item["T_by_step"])
            for field, value in trace["summary"].items():
                assert row[f"runtime_{field}{suffix}"] == ("" if value is None else str(value))
    assert history["evaluations"] == other["evaluations"]


def test_shanghai_defaults_and_shape_selection(cfg, tmp_path, sc, monkeypatch, capsys):
    cfg["data"]["processed_dir"] = str(tmp_path)
    scene = {
        "scenario_id": "test-01", "area_m": sc.size_m, "n_edges": sc.n_edges,
        "m_vehicles": sc.m_vehicles, "edges": ["a", "b"], "vehicles": ["c", "d"],
        "edge_pos": sc.edge_pos.tolist(), "vehicle_pos": sc.vehicle_pos.tolist(), "seed": 1,
    }
    (tmp_path / "scenarios.json").write_text(json.dumps({
        "version": 1, "source": "shanghai_telecom_taxi", "scenarios": [scene],
    }), encoding="utf-8")
    monkeypatch.setattr(cli, "load_config", lambda: copy.deepcopy(cfg))
    opts = cli.settings(cli.arguments().parse_args([]), cfg)
    assert opts["scenario_id"] == "1000-03" and opts["source"] == "shanghai"
    assert opts["seed"] == 7 and opts["episodes"] == 200 and opts["method"] == "all"
    assert cli.main(["--dry-run", "--area", "500", "--edges", "2", "--vehicles", "2"]) == 0
    assert "scenario=test-01 N=2 M=2" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["--dry-run", "--scenario-id", "missing"])


@pytest.mark.parametrize("options", [
    ["--area", "2000"], ["--seed", "-1"], ["--eval-every", "0"], ["--runtime-steps", "-1"],
    ["--source", "synthetic_uniform", "--scenario-id", "1000-03"], ["--episodes", "0"],
    ["--device", "cuda"], ["--both", "--method", "local"], ["--checkpoint-every", "0"],
])
def test_invalid_cli_options_fail_before_training(options, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as err:
        cli.main([*options, "--dry-run"])
    assert err.value.code == 2


@pytest.mark.parametrize("suffix", [".csv", ".pt", ".json"])
def test_refuses_to_replace_files(tiny_cli, tmp_path, suffix):
    out = tmp_path / "protected.json"
    existing = out.with_suffix(suffix)
    existing.write_bytes(b"original")
    with pytest.raises(SystemExit):
        cli.main(tiny_cli + ["--out", str(out)])
    assert existing.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [existing]


def test_three_groups_share_scenario_and_csv(tiny_cli, tmp_path, monkeypatch):
    out = tmp_path / "example" / "report.json"
    train_group = cli.train_group
    scenarios = []

    def tracked(method, obs, seed, device):
        scenarios.append(obs.scenario)
        assert seed == 7 and device == "cpu"
        return train_group(method, obs, seed, device)

    monkeypatch.setattr(cli, "train_group", tracked)
    threads = torch.get_num_threads()
    assert cli.main(tiny_cli + ["--out", str(out)]) == 0
    assert torch.get_num_threads() == threads
    assert len(scenarios) == 3 and all(sc is scenarios[0] for sc in scenarios)
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["complete"] and report["walltime_seconds"] > 0
    assert "edge_pos" not in report["scenario"] and "vehicle_pos" not in report["scenario"]
    hist = report["histories"]
    assert list(hist) == list(diag.METHODS)
    assert hist["local"]["episodes"][:2] == hist["federated"]["episodes"][:2]
    assert hist["local_reset"]["episodes"][:2] == hist["local"]["episodes"][:2]
    assert hist["local"]["evaluations"][0]["T_eval"] == (
        hist["federated"]["evaluations"][0]["pre"]["T_eval"]
    )
    summary = report["comparison"]
    assert summary["diagnostics"]["local_reset"]["paired_events"] == 2
    assert summary["diagnostics"]["local_reset"]["mean_delta_T"] == 0
    assert summary["diagnostics"]["local"]["mean_delta_T"] is None
    assert report["config"]["training"]["episodes"] == 5
    assert report["config"]["runtime"]["max_iterations"] == 3
    assert summary["federated_minus_local"] == pytest.approx(
        summary["federated_minus_local_reset"] + summary["local_reset_minus_local"]
    )
    with out.with_suffix(".csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 12
    assert rows[0]["T_pre"] == "" and rows[4]["delta_T"] == "0.0"
    assert rows[8]["T_pre"] != "" and rows[8]["q_cv"] == "0.0"
    assert cli.main(["--resume", str(out)]) == 0
    assert len(scenarios) == 3


@pytest.mark.parametrize("interrupted", ["local", "local_reset", "federated"])
def test_resume_matches_continuous_after_ring_wrap(tiny_cli, tmp_path, monkeypatch, interrupted):
    original = tmp_path / "reference.json"
    out = tmp_path / "restart.json"
    assert cli.main(tiny_cli + ["--out", str(original)]) == 0
    baseline = json.loads(original.read_text(encoding="utf-8"))
    save = cli.save_report

    def interrupt(path, report):
        save(path, report)
        history = report["histories"].get(interrupted)
        if history and len(history["episodes"]) == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "save_report", interrupt)
    assert cli.main(tiny_cli + ["--out", str(out)]) == 130
    partial = json.loads(out.read_text(encoding="utf-8"))
    assert not partial["complete"]
    assert interrupted not in partial["comparison"]["final_T_eval"]
    assert len(partial["histories"][interrupted]["episodes"]) == 3
    assert torch.load(out.with_suffix(".pt"), weights_only=True)["episode"] == 2
    with pytest.raises(SystemExit):
        cli.main(["--resume", str(out), "--seed", "99"])
    monkeypatch.setattr(cli, "save_report", save)
    assert cli.main(["--resume", str(out)]) == 0
    resumed = json.loads(out.read_text(encoding="utf-8"))
    assert resumed["complete"] and resumed["comparison"] == baseline["comparison"]
    for method in diag.METHODS:
        for key in ("episodes", "evaluations"):
            assert resumed["histories"][method][key] == baseline["histories"][method][key]
    assert out.with_suffix(".csv").read_bytes() == original.with_suffix(".csv").read_bytes()


def test_excel_lock_does_not_stop_training_or_lose_json(tiny_cli, tmp_path, monkeypatch):
    out = tmp_path / "locked.json"
    original = cli._replace_text

    def locked(path, payload):
        if path.suffix == ".csv":
            raise PermissionError("locked")
        original(path, payload)

    monkeypatch.setattr(cli, "_replace_text", locked)
    assert cli.main(tiny_cli + ["--out", str(out), "--method", "local"]) == 0
    content = out.read_bytes()
    assert json.loads(content)["complete"]
    assert not out.with_suffix(".csv").exists()
    monkeypatch.setattr(cli, "_replace_text", original)
    monkeypatch.setattr(cli, "train_group", lambda *args: pytest.fail("group reran"))
    assert cli.main(["--resume", str(out)]) == 0
    assert out.read_bytes() == content
    assert out.with_suffix(".csv").exists()


def test_restart_before_first_checkpoint_skips_completed_group(tiny_cli, tmp_path, monkeypatch):
    out = tmp_path / "early.json"
    save = cli.save_report

    def interrupt(path, report):
        save(path, report)
        if "local_reset" in report["histories"]:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "save_report", interrupt)
    assert cli.main(tiny_cli + ["--out", str(out)]) == 130
    before = json.loads(out.read_bytes())
    assert torch.load(out.with_suffix(".pt"), weights_only=True)["method"] == "local"
    monkeypatch.setattr(cli, "save_report", save)
    assert cli.main(["--resume", str(out)]) == 0
    report = json.loads(out.read_bytes())
    assert report["histories"]["local"] == before["histories"]["local"]
    assert report["histories"]["local_reset"]["episodes"][:2] == (
        before["histories"]["local"]["episodes"][:2]
    )


def test_refuses_changed_inputs_on_resume(tiny_cli, cfg, tmp_path, monkeypatch):
    out = tmp_path / "original.json"
    assert cli.main(tiny_cli + ["--out", str(out), "--method", "federated"]) == 0
    before = out.read_bytes()
    original = cli.scenario_for

    def changed_scene(config, opts):
        scene = original(config, opts)
        return replace(scene, vehicle_pos=scene.vehicle_pos + 0.1)

    monkeypatch.setattr(cli, "scenario_for", changed_scene)
    with pytest.raises(SystemExit):
        cli.main(["--resume", str(out)])
    monkeypatch.setattr(cli, "scenario_for", original)
    cfg["dqn"]["lr"] *= 2
    with pytest.raises(SystemExit):
        cli.main(["--resume", str(out)])
    assert before == out.read_bytes()


def test_runtime_override_does_not_change_training(tiny_cli, tmp_path):
    out = tmp_path / "short.json"
    other = tmp_path / "extended.json"
    args = tiny_cli + ["--method", "federated"]
    assert cli.main(args + ["--out", str(out)]) == 0
    assert cli.main(args + ["--out", str(other), "--runtime-steps", "8"]) == 0
    first, second = (json.loads(p.read_bytes()) for p in (out, other))
    assert first["histories"]["federated"]["episodes"] == (
        second["histories"]["federated"]["episodes"]
    )
    assert second["config"]["runtime"]["max_iterations"] == 8
    assert second["config"]["training"]["steps_per_episode"] == 3
