import csv
from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from scripts import compare_fedavg as m
from mcmfdrl.env.scenario import build_scenario


def tiny():
    cfg = m.load_config()
    cfg["data"]["source"] = "synthetic_uniform"
    cfg["training"].update(episodes=4, federation_every=2)
    cfg["dqn"].update(hidden=[8], batch_size=2, replay_capacity=5)
    cfg["scenarios"]["connected_edges"] = 1
    cfg["runtime"]["max_iterations"] = 3
    sc = build_scenario(cfg, dict(name="tiny", size_m=500, n_edges=2, m_vehicles=2), seed=1)
    return sc, cfg


@pytest.mark.skipif(
    not all(p.is_file() for p in (m.OLD, m.REF,)),
    reason="Requires the locally generated Shanghai reference runs",
)
def test_inputs():
    sc, meta, a, b = m.sources()
    assert (sc.m_vehicles, sc.n_edges) == (45, 9)
    assert json.loads(json.dumps(meta)) == meta
    assert len(b) == 28 and set(b) <= set(a)
    assert meta["config"]["training"]["federation_every"] == 10


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_sequential_conflict_and_return(order):
    sc, cfg = tiny()
    sc = replace(sc, conn=np.zeros((2,1), dtype=int), n_proc=1, mu_e=np.full(2, .06))
    limited = m.LimitedEnv(sc, cfg)
    normal = m.VECEnv(sc, cfg)
    assert all(limited.legal_actions(i)[0] for i in order)
    limited.step([0,0], order)
    normal.step([0,0], order)
    assert normal.w_e[0] == pytest.approx(.056)
    assert limited.w_e[0] == pytest.approx(.028)
    assert limited.plan[order[1],1] == 0
    normal.reset(limited.plan)
    np.testing.assert_allclose(normal.t_i, limited.t_i)
    np.testing.assert_allclose(normal.cap, limited.cap)
    assert limited.legal_actions(order[0])[1]
    limited.apply_action(order[0], 1)
    assert limited.w_e[0] == pytest.approx(0)


def test_soft():
    sc, cfg = tiny()
    agents = m.build_agents(sc, cfg)
    for a, x in zip(agents, [0.,4.]):
        a.set_parameters({k:torch.full_like(v, x) for k,v in a.get_parameters().items()})
    m.soft_average(agents)
    for a, x in zip(agents, [1.,3.]):
        for net in (a.online, a.target):
            assert all((p==x).all() for p in net.parameters())


def test_resume_and_export(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "DEST", tmp_path/"test")
    sc,cfg = tiny()
    meta = dict(config=cfg,settings=dict(seed=7))
    agents = m.build_agents(sc,cfg,seed=7)
    ref = {}
    for ep in (2,4):
        m.make_federator(agents)()
        ref[ep] = m.evaluate(sc,cfg,agents,False)
    starts=[]
    def simulate(sc,cfg,*,agents,episodes,seed,observer,aggregate,federate_every,**kw):
        start=observer.on_start(agents,np.random.default_rng(seed+99))
        starts.append((observer.group,start))
        for ep in range(start+1,episodes+1):
            if ep % federate_every == 0:
                aggregate()
            observer.after_episode(ep,0.5,None)
            if ep==2 and len(starts)==1:
                raise KeyboardInterrupt()
    monkeypatch.setattr(m, "train", simulate)
    with pytest.raises(KeyboardInterrupt):
        m.run(sc,meta,ref,ref)
    assert (m.DEST/"fedavg.pt").exists()
    m.run(sc,meta,ref,ref)
    m.run(sc,meta,ref,ref)
    assert starts == [("fedavg",0),("fedavg",2),("soft",0)]
    rows=list(csv.DictReader((m.DEST/"comparison.csv").read_text().splitlines()))
    assert [int(r["episode"]) for r in rows]==[2,4]
    assert all(r[k] for r in rows for k in m.LABELS)
    saved=(m.DEST/"comparison.json").read_bytes()
    assert json.loads(saved)["complete"]
    with pytest.raises(ValueError):
        m.run(sc,dict(meta,changed=True),ref,ref)
    assert (m.DEST/"comparison.json").read_bytes()==saved
