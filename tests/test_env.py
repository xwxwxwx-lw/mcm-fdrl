"""Tests for scenario generation, metrics and the VEC environment.

Two properties matter most here:
1. The incremental queueing state in ``VECEnv`` must equal a from-scratch
   recomputation after any sequence of moves (otherwise every learned policy is
   optimising the wrong reward).
2. On a one-vehicle, one-edge instance the best plan reachable by ``add``
   actions must equal the exhaustive grid optimum.
"""

from __future__ import annotations

import numpy as np
import pytest

from mcmfdrl.config import load_config, set_in
from mcmfdrl.env.scenario import build_scenario, initial_plan
from mcmfdrl.env.vec_env import VECEnv
from mcmfdrl.metrics import (
    component_times,
    plan_loads,
    system_response_time,
    vehicle_times,
)

AREA = {"name": "1000", "size_m": 1000, "n_edges": 4, "m_vehicles": 8}


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def sc(cfg):
    return build_scenario(cfg, AREA, seed=7)


@pytest.fixture()
def env(sc, cfg):
    return VECEnv(sc, cfg)


class TestScenario:
    def test_shapes(self, sc):
        assert sc.conn.shape == (sc.m_vehicles, sc.c)
        assert sc.rate.shape == (sc.m_vehicles, sc.c)
        assert sc.density.shape == (sc.n_edges,)
        assert np.all(sc.rate > 0)
        assert np.all(sc.density >= 0)

    def test_connectivity_uses_nearest_edges(self, sc):
        # stored links must be exactly the c nearest edges, in ascending distance
        for i in range(sc.m_vehicles):
            d = np.linalg.norm(sc.edge_pos - sc.vehicle_pos[i], axis=1)
            assert np.allclose(d[sc.conn[i]], sc.dist[i])
            assert np.allclose(np.sort(d)[: sc.c], sc.dist[i])

    def test_every_vehicle_can_run_all_local(self, sc):
        # C3 must hold before any offloading decision is made
        assert np.all(sc.lam < sc.mu_v)

    def test_initial_plan_conserves_task_volume(self, sc):
        plan = initial_plan(sc, "all_local")
        assert np.allclose(plan.sum(axis=1), sc.lam)
        uniform = initial_plan(sc, "uniform")
        assert np.allclose(uniform.sum(axis=1), sc.lam)
        assert np.all(uniform > 0)


class TestMetrics:
    def test_all_local_time_equals_local_queueing(self, sc):
        plan = initial_plan(sc, "all_local")
        t, t_i = system_response_time(sc, plan, mode="parallel_max")
        expected = 1.0 / (sc.mu_v - sc.lam)
        assert np.allclose(t_i, expected)
        assert t == pytest.approx(expected.mean())

    def test_loads_aggregate_correctly(self, sc):
        plan = initial_plan(sc, "uniform")
        w_v, w_e = plan_loads(sc, plan)
        assert np.allclose(w_v, plan[:, 0])
        assert w_e.sum() == pytest.approx((sc.lam * sc.c / (sc.c + 1)).sum())

    def test_T_is_mean_of_vehicle_times(self, sc):
        rng = np.random.default_rng(0)
        plan = initial_plan(sc, "all_local")
        plan[:, 1:] = 0.0
        t, t_i = system_response_time(sc, plan, mode="fraction")
        assert t == pytest.approx(t_i.mean())

    def test_component_times_shapes(self, sc):
        comp = component_times(sc, initial_plan(sc, "all_local"))
        assert comp["t_v"].shape == (sc.m_vehicles,)
        assert comp["t_e"].shape == (sc.n_edges,)
        assert comp["t_off"].shape == (sc.m_vehicles, sc.c)

    def test_parallel_max_ignores_inactive_components(self, sc):
        plan = initial_plan(sc, "all_local")  # everything local
        comp = component_times(sc, plan)
        t_i = vehicle_times(sc, plan, comp, mode="parallel_max")
        assert np.allclose(t_i, comp["t_v"])

    def test_invalid_plan_rejected(self, sc):
        with pytest.raises(ValueError):
            plan_loads(sc, np.zeros((sc.m_vehicles, sc.c)))  # wrong shape
        negative = initial_plan(sc, "all_local")
        negative[0, 0] = -1.0
        with pytest.raises(ValueError):
            plan_loads(sc, negative)

    def test_unknown_mode_rejected(self, sc):
        plan = initial_plan(sc, "all_local")
        with pytest.raises(ValueError):
            system_response_time(sc, plan, mode="nonsense")


class TestEnvironment:
    def test_state_shape_matches_paper_input(self, env):
        assert env.state_dim == 5 * env.c + 3 == 18  # c=3
        assert env.action_dim == 2 * env.c == 6
        state = env.state()
        assert state.shape == (env.m, 18)
        assert np.all(np.isfinite(state))

    def test_reset_returns_all_local(self, env):
        state = env.state()
        plan = env.plan
        assert np.allclose(plan.sum(axis=1), env.sc.lam)
        assert np.allclose(plan[:, 0], env.sc.lam)
        # o/lambda block is 1.0 on the local column and 0 elsewhere
        assert np.allclose(state[:, -env.c - 1], 1.0)
        assert np.allclose(state[:, -env.c :], 0.0)

    def test_initial_legal_actions(self, env):
        legal = env.legal_actions(0)
        assert legal[: env.c].any()          # every nearest edge takes load
        assert not legal[1 : 2 * env.c : 2].any()  # nothing to decrease yet

    def test_add_moves_theta_and_conserves_volume(self, env):
        before = env.plan[0].copy()
        theta = env.theta[0]
        env.apply_action(0, 0)
        assert env.plan[0, 0] == pytest.approx(before[0] - theta)
        assert env.plan[0, 1] == pytest.approx(before[1] + theta)
        assert env.plan[0].sum() == pytest.approx(env.sc.lam[0])

    def test_illegal_action_raises(self, env):
        with pytest.raises(ValueError):
            env.apply_action(0, 1)  # dec with nothing offloaded

    def test_incremental_matches_full_recompute(self, env):
        rng = np.random.default_rng(11)
        for _ in range(60):
            i = int(rng.integers(env.m))
            legal = np.flatnonzero(env.legal_actions(i))
            if legal.size == 0:
                continue
            env.apply_action(i, int(rng.choice(legal)))
            t_full, t_i_full = env.full_response_time()
            assert np.allclose(env.t_i, t_i_full, rtol=1e-9, atol=1e-9), (
                f"incremental state diverged after move on vehicle {i}"
            )
            assert np.isclose(np.mean(env.t_i), t_full, rtol=1e-9)

    def test_reward_is_positive_when_time_improves(self, env):
        before, after = env.apply_action(0, 0)
        assert after < before
        assert before - after > 0

    def test_step_ignores_illegal_actions(self, env):
        actions = np.full(env.m, -1)  # nothing to do
        _, rewards, info = env.step(actions)
        assert np.allclose(rewards, 0.0)
        assert info["T"] == pytest.approx(float(np.mean(env.t_i)))

    def test_offloading_beats_all_local(self, env):
        t_local = float(np.mean(env.t_i))
        for _ in range(env.m * env.c):
            progressed = False
            for i in range(env.m):
                legal = np.flatnonzero(env.legal_actions(i))
                if legal.size:
                    env.apply_action(i, int(legal[0]))
                    progressed = True
            if not progressed:
                break
        assert float(np.mean(env.t_i)) < t_local


class TestBruteForceOptimum:
    """M=1, N=1: add-steps visit every grid point, so the path optimum is exact."""

    def test_env_path_reaches_grid_optimum(self, cfg):
        micro_cfg = set_in(cfg, "scenarios.connected_edges", 1)
        area = {"name": "micro", "size_m": 1000, "n_edges": 1, "m_vehicles": 1}
        sc = build_scenario(micro_cfg, area, seed=3)
        env = VECEnv(sc, micro_cfg)

        lam = float(sc.lam[0])
        theta = float(env.theta[0])
        n_steps = int(round(lam / theta))

        # exhaustive grid over o_1 = k * theta (o_0 = lambda - o_1)
        grid = []
        for k in range(n_steps + 1):
            plan = np.array([[lam - k * theta, k * theta]])
            grid.append(system_response_time(sc, plan, mode=env.mode)[0])

        # walk the environment along the same grid
        path = [float(np.mean(env.t_i))]
        for _ in range(n_steps):
            legal = np.flatnonzero(env.legal_actions(0))
            if 0 not in legal:
                break
            env.apply_action(0, 0)
            path.append(float(np.mean(env.t_i)))

        assert min(path) == pytest.approx(min(grid), rel=1e-9)
        assert len(path) == len(grid)

    def test_optimum_is_not_an_endpoint(self, cfg):
        """Sanity: the best split sits strictly between all-local and all-edge."""
        micro_cfg = set_in(cfg, "scenarios.connected_edges", 1)
        area = {"name": "micro", "size_m": 1000, "n_edges": 1, "m_vehicles": 1}
        sc = build_scenario(micro_cfg, area, seed=3)
        lam = float(sc.lam[0])
        theta = 0.04 * lam
        n_steps = int(round(lam / theta))
        values = []
        for k in range(n_steps + 1):
            plan = np.array([[lam - k * theta, k * theta]])
            values.append(system_response_time(sc, plan, mode="parallel_max")[0])
        best = int(np.argmin(values))
        assert 0 < best < n_steps, f"degenerate optimum at index {best}"
