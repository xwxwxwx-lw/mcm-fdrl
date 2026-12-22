import csv
import json
import sys
import numpy as np
import pytest
import torch

from scripts import compare_soft90_controls as m
from test_compare_local_weights import tiny


@pytest.mark.skipif(
    not all(p.is_file() for p in (m.SOURCE,)),
    reason="Requires the locally generated Shanghai reference runs",
)
def test_preview(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "DEST", tmp_path/"preview")
    monkeypatch.setattr(sys, "argv", ["compare_soft90_controls.py"])
    monkeypatch.setattr(m, "run", lambda *_: pytest.fail("started run"))
    m.main()
    assert not m.DEST.exists()
    sc, meta, baseline = m.sources()
    assert (sc.m_vehicles, sc.n_edges, meta["config"]["dqn"]["target_sync_steps"]) == (45,9,200)
    assert meta == json.loads(json.dumps(meta))
    old = list(csv.DictReader(m.SOURCE.with_suffix(".csv").read_text().splitlines()))
    assert len(old) == len(baseline) == 28
    for row, r in zip(baseline, old):
        assert row["A"] == float(r["soft90"]) and row["local"] == float(r["local"])


def inject(agents):
    # Nonzero Adam state using artificial gradients only.
    for i, a in enumerate(agents):
        for v in a.online.parameters():
            v.grad = torch.full_like(v, 0.1*(i+1))
        a.optimizer.step()
        a.optimizer.zero_grad()
        a.steps += 1


@pytest.mark.parametrize("group,reset,sync", [
    ("A",True,True),("B",False,True),("C",True,False),("D",False,False)])
def test_switches(group,reset,sync):
    sc,meta,_ = tiny()
    agents = m.prev.build_agents(sc, meta["config"])
    inject(agents)
    old = []
    for i,a in enumerate(agents):
        with torch.no_grad():
            for param in a.online.parameters():
                param.fill_(4.*i)
            for param in a.target.parameters():
                param.fill_(-1)
        old.append((a.optimizer, list(a.online.parameters()), a.buffer))
    m.aggregate(agents, **m.GROUPS[group])
    for i,a in enumerate(agents):
        optimizer, params, replay = old[i]
        assert (a.optimizer is not optimizer) == reset
        assert a.buffer is replay and a.steps == 1
        assert not reset or not a.optimizer.state
        for p,v,t in zip(params,a.online.parameters(),a.target.parameters(),strict=True):
            assert v is p
            expected = .2 if i==0 else 3.8
            torch.testing.assert_close(v,torch.full_like(v,expected))
            torch.testing.assert_close(t,torch.full_like(t,expected if sync else -1))
            if not reset:
                assert a.optimizer.state[p]["step"] == 1 and a.optimizer.state[p]["exp_avg"].abs().sum() > 0
        assert a.target_sync_steps == meta["config"]["dqn"]["target_sync_steps"]


def test_contrasts():
    row = dict(A=5,B=3,C=6,D=1)
    assert m.contrasts([row]) == dict(keep_adam_with_sync=-2, keep_adam_without_sync=-5,
        skip_sync_with_reset=1,skip_sync_without_reset=-2,interaction=-3)


def fake_inputs():
    sc,meta,_ = tiny()
    cfg = meta["config"]
    agents = m.prev.build_agents(sc, cfg, seed=meta["seed"])
    rows=[]
    for ep in (2,4):
        inject(agents)
        inject(agents)
        pre = m.prev.evaluate(sc,cfg,agents,False)
        m.weights.aggregate(agents, .90)
        post = m.prev.evaluate(sc,cfg,agents,False)
        if ep == 2:
            meta["first"] = {"pre":pre["T_by_step"],"post":post["T_by_step"]}
        row = dict(episode=ep, local=1.)
        m.add_metrics(row,"A",dict(pre=pre, post=post))
        rows.append(row)
    return sc, meta, rows


def simulate(sc,cfg,*,agents,observer,seed,episodes,aggregate,federate_every,**kw):
    start=observer.on_start(agents,np.random.default_rng(seed+99))
    for ep in range(start+1,episodes+1):
        inject(agents)
        if ep % federate_every==0:
            observer.before_aggregate(ep)
            aggregate()
        observer.after_episode(ep,1.,None)


def test_first_validation(tmp_path,monkeypatch):
    monkeypatch.setattr(m,"DEST",tmp_path/"bad")
    monkeypatch.setattr(m.prev,"train",simulate)
    sc,meta,rows=fake_inputs()
    meta["first"]["post"]=[99.]
    with pytest.raises(RuntimeError,match="First post"):
        m.run(sc,meta,rows)


@pytest.mark.parametrize("group,ep", [("B",2),("C",4),("D",2)])
def test_resume(tmp_path,monkeypatch,group,ep):
    monkeypatch.setattr(m.prev,"train",simulate)
    args=fake_inputs()
    monkeypatch.setattr(m,"DEST",tmp_path/"full")
    m.run(*args)
    expected=json.loads((m.DEST/"comparison.json").read_bytes())
    monkeypatch.setattr(m,"DEST",tmp_path/"resumed")
    save=m.prev.save_checkpoint
    def interrupt(*a):
        save(*a)
        if a[2:4]==(group,ep):
            raise KeyboardInterrupt()
    monkeypatch.setattr(m.prev,"save_checkpoint",interrupt)
    with pytest.raises(KeyboardInterrupt):
        m.run(*args)
    monkeypatch.setattr(m.prev,"save_checkpoint",save)
    m.run(*args)
    data=(m.DEST/"comparison.json").read_bytes()
    got=json.loads(data)
    assert got["complete"]
    for k in ("histories","summary","contrasts_s"):
        assert got[k]==expected[k]
    assert list(got["histories"])==["B","C","D"]
    rows=list(csv.DictReader((m.DEST/"comparison.csv").read_text().splitlines()))
    assert len(rows)==2 and all(all(r.values()) for r in rows)
    for key in ("B","C","D"):
        state=torch.load(m.DEST/(key+".pt"),map_location="cpu",weights_only=True)
        original=torch.load(tmp_path/"full"/(key+".pt"),map_location="cpu",weights_only=True)
        assert (state["episode"],state["method"],state["run_id"])==(4,key,got["run_id"])
        for a,b in zip(state["agents"],original["agents"]):
            assert bool(a["optimizer"]["state"]) == (key!="C")
            for net in ("online","target"):
                for k in a[net]:
                    assert torch.equal(a[net][k],b[net][k])
    monkeypatch.setattr(m.prev,"train",lambda *a,**k:pytest.fail("restarted"))
    m.run(*args)
    with pytest.raises(ValueError,match="No files changed"):
        m.run(args[0],dict(args[1],seed=21),args[2])
    assert (m.DEST/"comparison.json").read_bytes()==data
