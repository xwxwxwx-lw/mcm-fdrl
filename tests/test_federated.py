"""Tests for FedAvg aggregation and the federated training loop."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mcmfdrl.config import load_config, set_in  # noqa: E402
from mcmfdrl.env.scenario import build_scenario  # noqa: E402
from mcmfdrl.train.federated import fedavg, make_federator, train_federated  # noqa: E402
from mcmfdrl.train.local import build_agents, train  # noqa: E402

AREA = {"name": "tiny", "size_m": 500, "n_edges": 2, "m_vehicles": 2}


@pytest.fixture(scope="module")
def base_cfg():
    return load_config()


@pytest.fixture()
def cfg(base_cfg):
    c = set_in(base_cfg, "scenarios.connected_edges", 1)
    c = set_in(c, "dqn.batch_size", 2)
    c = set_in(c, "dqn.replay_capacity", 200)
    c = set_in(c, "training.steps_per_episode", 3)
    c = set_in(c, "training.federation_every", 2)
    return c


@pytest.fixture()
def sc(cfg):
    return build_scenario(cfg, AREA, seed=1)


def _fill(agent, value: float) -> None:
    with torch.no_grad():
        for param in agent.online.parameters():
            param.fill_(value)


def _params(agent):
    return {k: v.clone() for k, v in agent.online.state_dict().items()}


class TestFedAvg:
    def test_averages_two_models(self, cfg, sc):
        agents = build_agents(sc, cfg, seed=0)
        _fill(agents[0], 0.0)
        _fill(agents[1], 2.0)
        global_params = fedavg(agents)
        for value in global_params.values():
            assert torch.allclose(value, torch.full_like(value, 1.0))

    def test_identical_models_are_unchanged(self, cfg, sc):
        agents = build_agents(sc, cfg, seed=0)
        for agent in agents:
            _fill(agent, 0.5)
        global_params = fedavg(agents)
        for value in global_params.values():
            assert torch.allclose(value, torch.full_like(value, 0.5))

    def test_requires_agents(self):
        with pytest.raises(ValueError):
            fedavg([])

    def test_federator_broadcasts_to_every_agent(self, cfg, sc):
        agents = build_agents(sc, cfg, seed=0)
        _fill(agents[0], 0.0)
        _fill(agents[1], 1.0)
        make_federator(agents)()
        probe = np.zeros(5 * sc.c + 3, dtype=np.float32)
        assert np.allclose(agents[0].q_values(probe), agents[1].q_values(probe))


class TestFederatedTraining:
    def test_parameters_are_synchronised_after_training(self, cfg, sc):
        history = train_federated(sc, cfg, episodes=4, seed=2, eval_every=0, verbose=False)
        agents = history["agents"]
        first = _params(agents[0])
        for agent in agents[1:]:
            other = _params(agent)
            for key in first:
                assert torch.allclose(first[key], other[key])

    def test_federation_events_are_recorded(self, cfg, sc):
        history = train_federated(sc, cfg, episodes=4, seed=2, eval_every=0, verbose=False)
        # federation_every = 2 -> episodes 2 and 4
        assert history["federated_episodes"] == [2, 4]

    def test_local_training_leaves_models_distinct(self, cfg, sc):
        history = train(sc, cfg, episodes=4, seed=3, eval_every=0, verbose=False)
        agents = history["agents"]
        probe = np.zeros(5 * sc.c + 3, dtype=np.float32)
        assert not np.allclose(agents[0].q_values(probe), agents[1].q_values(probe))

    def test_requires_positive_federation_period(self, cfg, sc):
        bad = set_in(cfg, "training.federation_every", 0)
        with pytest.raises(ValueError):
            train_federated(sc, bad, episodes=2, eval_every=0, verbose=False)
