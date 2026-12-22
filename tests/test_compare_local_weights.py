import csv
import json
import sys

import pytest
import torch

from scripts import compare_local_weights as m
from mcmfdrl.agents.dqn import DQNAgent
from mcmfdrl.env.scenario import build_scenario


def tiny():
    cfg = m.prev.load_config()
    cfg["data"]["source"] = "synthetic_uniform"
    cfg["training"].update(episodes=4, federation_every=2, steps_per_episode=3)
    cfg["dqn"].update(hidden=[8], batch_size=2, replay_capacity=5)
    cfg["scenarios"]["connected_edges"] = 1
    cfg["runtime"]["max_iterations"] = 3
    sc = build_scenario(cfg, dict(name="tiny", size_m=500, n_edges=2, m_vehicles=2), seed=1)
    meta = dict(config=cfg, seed=7, weights=m.WEIGHTS, eval_interval=2)
    baseline = [dict(episode=ep, local=1.1, fedavg=2., soft50=1.) for ep in (2, 4)]
    return sc, meta, baseline


@pytest.mark.skipif(
    not all(p.is_file() for p in (m.PREVIOUS,)),
    reason="Requires the locally generated Shanghai reference runs",
)
def test_preview_and_baselines(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(m, "DEST", tmp_path / "dest")
    monkeypatch.setattr(sys, "argv", ["compare_local_weights.py"])
    monkeypatch.setattr(m, "run", lambda *a: pytest.fail("preview started a run"))
    m.main()
    assert "Read-only preview" in capsys.readouterr().out
    assert not m.DEST.exists()
    sc, meta, baseline = m.sources()
    assert (sc.n_edges, sc.m_vehicles) == (9, 45)
    assert meta == json.loads(json.dumps(meta))
    assert meta["runtime_cap"] is None and meta["eval_interval"] == 10
    assert m.WEIGHTS == {"soft75": .75, "soft90": .90, "local_reset": 1.}
    rows = list(csv.DictReader(m.PREVIOUS.with_suffix(".csv").read_text().splitlines()))
    assert len(rows) == len(baseline) == 28
    for row, old in zip(baseline, rows):
        for k in ("episode", *m.BASE):
            assert row[k] == float(old["soft" if k == "soft50" else k])


def test_incomplete_baseline(tmp_path, monkeypatch):
    path = tmp_path / "incomplete.json"
    path.write_text('{"complete":false}')
    monkeypatch.setattr(m.prev, "sources", lambda: (None, {}, {}, {}))
    monkeypatch.setattr(m, "PREVIOUS", path)
    with pytest.raises(ValueError, match="comparison"):
        m.sources()


@pytest.mark.parametrize("keep, expected", [(0., (2., 2.)), (.5, (1., 3.)),
    (.75, (.5, 3.5)), (.9, (.2, 3.8)), (1., (0., 4.))])
def test_mix_target_adam_and_local_buffer(keep, expected, monkeypatch):
    sc, meta, _ = tiny()
    agents = m.prev.build_agents(sc, meta["config"])
    old = []
    for i, agent in enumerate(agents):
        with torch.no_grad():
            for param in agent.online.parameters():
                param.fill_(i * 4.)
            for param in agent.target.parameters():
                param.fill_(-1.)
        agent.steps = 100 + i
        old.append((agent.buffer, agent.optimizer))
    if keep == 1.:
        monkeypatch.setattr(m.prev, "fedavg", lambda *_: pytest.fail("averaged in reset control"))
    m.aggregate(agents, keep)
    for i, agent in enumerate(agents):
        assert agent.steps == 100 + i and agent.buffer is old[i][0]
        assert agent.optimizer is not old[i][1] and not agent.optimizer.state
        for net in (agent.online, agent.target):
            for v in net.parameters():
                torch.testing.assert_close(v, torch.full_like(v, expected[i]))


@pytest.mark.parametrize("bad", [-.1, 1.1, float("nan")])
def test_bad_weight(bad):
    with pytest.raises(ValueError, match="share"):
        m.aggregate([], bad)


@pytest.mark.parametrize("interrupt_at", [2, 4])
def test_resume_and_export(tmp_path, monkeypatch, interrupt_at):
    # Exercise the actual observer hooks and checkpoint loader with simulated
    # updates in a two-car scenario. Never train on the research dataset.
    sc, meta, base = tiny()
    def simulate_step(self):
        self.steps += 1
        with torch.no_grad():
            next(self.online.parameters()).add_(self._rng.uniform(-.02, .02))
        return .125
    monkeypatch.setattr(DQNAgent, "train_step", simulate_step)
    monkeypatch.setattr(m, "DEST", tmp_path / "continuous")
    m.run(sc, meta, base)
    expected = json.loads((m.DEST / "comparison.json").read_bytes())
    assert expected["complete"] and list(expected["summary"]) == list(m.LABELS)
    old_save = m.prev.save_checkpoint
    monkeypatch.setattr(m, "DEST", tmp_path / "resumed")
    def interrupt(*args):
        old_save(*args)
        if args[2] == "soft90" and args[3] == interrupt_at:
            raise KeyboardInterrupt()
    monkeypatch.setattr(m.prev, "save_checkpoint", interrupt)
    with pytest.raises(KeyboardInterrupt):
        m.run(sc, meta, base)
    path = m.DEST / "comparison.json"
    assert not json.loads(path.read_bytes())["complete"]
    assert (m.DEST / "soft90.pt").is_file()
    monkeypatch.setattr(m.prev, "save_checkpoint", old_save)
    restored = []
    old_restore = m.prev.restore_checkpoint
    def restore(*args):
        restored.append(args[2])
        old_restore(*args)
    monkeypatch.setattr(m.prev, "restore_checkpoint", restore)
    m.run(sc, meta, base)
    assert restored == ["soft90"]
    saved = path.read_bytes()
    result = json.loads(saved)
    assert result["histories"] == expected["histories"]
    for group in m.WEIGHTS:
        state = torch.load(m.DEST / (group + ".pt"), map_location="cpu", weights_only=True)
        assert (state["episode"], state["method"], state["run_id"]) == (4, group, result["run_id"])
        agents = m.prev.build_agents(sc, meta["config"])
        for agent, record in zip(agents, state["agents"], strict=True):
            agent.online.load_state_dict(record["online"])
        ev = m.prev.evaluate(sc, meta["config"], agents, limited=False)
        assert ev == result["histories"][group]["evaluations"][-1]["post"]
    assert result["summary"] == expected["summary"]
    assert result["summary"]["local_reset"]["mean_post_minus_pre"] == 0
    rows = list(csv.DictReader((m.DEST / "comparison.csv").read_text().splitlines()))
    assert [int(r["episode"]) for r in rows] == [2, 4]
    assert all(float(r["local_reset_delta"]) == 0 for r in rows)
    for r in rows:
        for k in m.WEIGHTS:
            assert float(r[k+"_delta"]) == pytest.approx(float(r[k]) - float(r[k+"_pre"]))
    monkeypatch.setattr(m.prev, "train", lambda *a, **kw: pytest.fail("repeated a completed run"))
    m.run(sc, meta, base)
    with pytest.raises(ValueError, match="No files changed"):
        m.run(sc, dict(meta, seed=21), base)
    assert path.read_bytes() == saved
