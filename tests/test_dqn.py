"""Tests for the Q-network, replay buffer, DQN agent and Algorithm 4."""

from __future__ import annotations

import numpy as np
import pytest

# torch is an optional dependency until Phase 1's second half needs it
torch = pytest.importorskip("torch")

from mcmfdrl.agents.dqn import DQNAgent  # noqa: E402
from mcmfdrl.agents.replay import ReplayBuffer  # noqa: E402
from mcmfdrl.config import load_config, set_in  # noqa: E402
from mcmfdrl.models.qnet import QNet  # noqa: E402
from mcmfdrl.runtime.decision import select_action  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture()
def fast_cfg(cfg):
    """Small buffer so tests do not have to fill 100k transitions."""
    return set_in(cfg, "dqn.replay_capacity", 500)


class TestQNet:
    def test_output_shape(self):
        net = QNet(18, 6)
        out = net(torch.zeros(4, 18))
        assert out.shape == (4, 6)

    def test_architecture_matches_paper(self):
        net = QNet(18, 6, hidden=(128, 128))
        linears = [m for m in net.net if isinstance(m, torch.nn.Linear)]
        assert [m.in_features for m in linears] == [18, 128, 128]
        assert [m.out_features for m in linears] == [128, 128, 6]
        relus = [m for m in net.net if isinstance(m, torch.nn.ReLU)]
        assert len(relus) == 2


class TestReplayBuffer:
    def test_push_and_sample(self):
        buffer = ReplayBuffer(10, 4, 2, seed=0)
        for k in range(5):
            buffer.push(
                np.full(4, k, dtype=np.float32),
                k % 2,
                float(k),
                np.full(4, k + 1, dtype=np.float32),
                np.array([True, False]),
            )
        assert len(buffer) == 5
        batch = buffer.sample(3)
        assert batch["states"].shape == (3, 4)
        assert batch["actions"].shape == (3,)
        assert batch["next_legal"].shape == (3, 2)

    def test_ring_buffer_wraps(self):
        buffer = ReplayBuffer(3, 2, 2, seed=0)
        for k in range(7):
            buffer.push(np.zeros(2), 0, 0.0, np.zeros(2), np.ones(2, dtype=bool))
        assert len(buffer) == 3

    def test_empty_buffer_rejects_sampling(self):
        with pytest.raises(ValueError):
            ReplayBuffer(3, 2, 2).sample(1)


class TestSelectAction:
    def test_picks_best_legal(self):
        q = np.array([0.9, 0.1, 0.5])
        legal = np.array([True, False, True])
        assert select_action(q, legal, tau=0.03) == 0

    def test_never_picks_illegal_even_if_highest(self):
        q = np.array([9.0, 0.2])
        legal = np.array([False, True])
        assert select_action(q, legal, tau=0.03) == 1

    def test_returns_none_below_threshold(self):
        q = np.array([0.01, 0.02])
        legal = np.array([True, True])
        assert select_action(q, legal, tau=0.03) is None

    def test_returns_none_without_legal_actions(self):
        assert select_action(np.zeros(3), np.zeros(3, dtype=bool), tau=0.03) is None


class TestDQNAgent:
    def test_training_waits_for_a_full_batch(self, cfg, fast_cfg):
        agent = DQNAgent(18, 6, fast_cfg, seed=0)
        for _ in range(5):
            agent.push(np.zeros(18), 0, 0.0, np.zeros(18), np.ones(6, dtype=bool))
        assert agent.train_step() is None

    def test_epsilon_decays(self, cfg, fast_cfg):
        agent = DQNAgent(18, 6, fast_cfg, seed=0)
        assert agent.epsilon == pytest.approx(agent.eps_start)
        agent.steps = agent.eps_decay_steps
        assert agent.epsilon == pytest.approx(agent.eps_end)

    def test_parameter_roundtrip(self, cfg, fast_cfg):
        a = DQNAgent(18, 6, fast_cfg, seed=1)
        b = DQNAgent(18, 6, fast_cfg, seed=2)
        b.set_parameters(a.get_parameters())
        probe = np.random.default_rng(0).normal(size=18).astype(np.float32)
        assert np.allclose(a.q_values(probe), b.q_values(probe))

    def test_agent_learns_a_two_armed_bandit(self, cfg, fast_cfg):
        """End-to-end sanity: action 1 pays 1.0, action 0 pays 0.0."""
        agent = DQNAgent(18, 2, fast_cfg, seed=3)
        state = np.zeros(18, dtype=np.float32)
        legal = np.ones(2, dtype=bool)

        for _ in range(1500):
            action = agent.select_action(state, legal, epsilon=0.3)
            reward = 1.0 if action == 1 else 0.0
            agent.push(state, action, reward, state, legal)
            agent.train_step()

        greedy = agent.select_action(state, legal, epsilon=0.0)
        assert greedy == 1, f"agent failed the bandit test (picked {greedy})"
        assert agent.q_values(state)[1] > agent.q_values(state)[0]
