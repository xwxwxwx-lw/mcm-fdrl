"""The VEC environment used by every method (paper Sec. IV-A).

The environment keeps the queueing state incrementally: a single ``add``/``dec``
move touches one vehicle and one edge, so only the vehicles attached to that edge
need their response time refreshed.  ``full_recompute()`` rebuilds everything from
scratch and exists mainly so tests can prove the incremental path is exact.

State layout per agent (dimension ``4c + 3``)::

    [ f(c+1) | rho(c+1) | rt(c) | density(c) | o(c+1) ]

Actions per agent (dimension ``2c``)::

    [add_1, dec_1, add_2, dec_2, ..., add_c, dec_c]

``add_j`` moves ``theta`` task/s from local execution to connected edge ``j``
(paper Sec. IV-A state-transition), ``dec_j`` moves it back.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import get_in
from ..metrics import COMPONENT_MODES, component_times, vehicle_times
from .queueing import erlang_c
from .scenario import Scenario, initial_plan

__all__ = ["VECEnv"]

_F_SCALE = 5e9      # max cpu frequency, for normalisation
_RT_SCALE = 50e6    # max V2I rate, bit/s
_DENSITY_SCALE = 20.0


class VECEnv:
    """Multi-vehicle offloading environment with an incremental queueing state."""

    def __init__(
        self,
        scenario: Scenario,
        config: dict[str, Any],
        mode: str | None = None,
    ) -> None:
        self.sc = scenario
        self.config = config
        self.mode = mode or get_in(config, "response_time_mode", "fraction")
        if self.mode not in COMPONENT_MODES:
            raise ValueError(f"unknown response_time_mode: {self.mode!r}")

        self.m = scenario.m_vehicles
        self.c = scenario.c
        self.n = scenario.n_edges
        self.theta = np.full(
            self.m, float(get_in(config, "tasks.adjustment_ratio")) * scenario.lam
        )
        self.cap = scenario.edge_capacity

        # edge -> [(vehicle index, slot in that vehicle's connection list)]
        self.vehicles_by_edge: list[list[tuple[int, int]]] = [[] for _ in range(self.n)]
        for i in range(self.m):
            for slot in range(self.c):
                self.vehicles_by_edge[scenario.conn[i, slot]].append((i, slot))

        self.reset()

    # ------------------------------------------------------------------ state
    @property
    def state_dim(self) -> int:
        # (c+1) f + (c+1) rho + c rt + c density + (c+1) o  =  5c + 3
        return 5 * self.c + 3

    @property
    def action_dim(self) -> int:
        return 2 * self.c

    def reset(self, plan: np.ndarray | None = None) -> np.ndarray:
        self.plan = (
            initial_plan(self.sc, "all_local").copy()
            if plan is None
            else np.array(plan, dtype=float)
        )
        self._recompute_components()
        return self.state()

    def _recompute_components(self) -> None:
        comp = component_times(self.sc, self.plan)
        self.w_v = comp["w_v"]
        self.w_e = comp["w_e"]
        self.t_v = comp["t_v"]
        self.t_e = comp["t_e"]
        self.t_off = comp["t_off"]
        self.t_i = vehicle_times(self.sc, self.plan, comp, mode=self.mode)

    def state(self) -> np.ndarray:
        """Return the ``(M, 5c+3)`` state matrix, normalised to O(1) values."""
        sc = self.sc
        k = self.c
        out = np.empty((self.m, self.state_dim), dtype=np.float32)
        pos = 0

        out[:, pos] = sc.f_v / _F_SCALE
        pos += 1
        out[:, pos : pos + k] = sc.f_e[sc.conn] / _F_SCALE
        pos += k

        out[:, pos] = self.w_v / sc.mu_v
        pos += 1
        out[:, pos : pos + k] = self.w_e[sc.conn] / self.cap[sc.conn]
        pos += k

        out[:, pos : pos + k] = sc.rate / _RT_SCALE
        pos += k
        out[:, pos : pos + k] = sc.density[sc.conn] / _DENSITY_SCALE
        pos += k

        out[:, pos : pos + k + 1] = self.plan / sc.lam[:, None]
        return out

    # ----------------------------------------------------------------- acting
    def legal_actions(self, i: int) -> np.ndarray:
        """Boolean mask of length ``2c``: which adjustments keep C3/C4 feasible."""
        legal = np.zeros(self.action_dim, dtype=bool)
        theta = self.theta[i]
        load_local = self.plan[i, 0]
        mu_v = self.sc.mu_v[i]
        for j in range(self.c):
            edge = self.sc.conn[i, j]
            # add_j: local -> edge j
            if (
                load_local >= theta - 1e-9
                and self.w_e[edge] + theta < self.cap[edge] - 1e-9
                and self.w_v[i] - theta < mu_v - 1e-9
            ):
                legal[2 * j] = True
            # dec_j: edge j -> local
            if (
                self.plan[i, j + 1] >= theta - 1e-9
                and self.w_v[i] + theta < mu_v - 1e-9
                and self.w_e[edge] - theta < self.cap[edge] - 1e-9
            ):
                legal[2 * j + 1] = True
        return legal

    def apply_action(self, i: int, action: int) -> tuple[float, float]:
        """Execute one legal action for agent ``i``; returns (t_before, t_after)."""
        if action < 0 or action >= self.action_dim:
            raise ValueError(f"action out of range: {action}")
        if not self.legal_actions(i)[action]:
            raise ValueError(f"illegal action {action} for vehicle {i}")

        j, remainder = divmod(action, 2)
        is_add = remainder == 0   # even index = add, odd index = dec
        edge = self.sc.conn[i, j]
        theta = self.theta[i]
        before = float(self.t_i[i])

        if is_add:
            self.plan[i, 0] -= theta
            self.plan[i, j + 1] += theta
            self.w_v[i] -= theta
            self.w_e[edge] += theta
        else:
            self.plan[i, j + 1] -= theta
            self.plan[i, 0] += theta
            self.w_v[i] += theta
            self.w_e[edge] -= theta

        self._refresh_vehicle(i)
        self._refresh_edge(edge)
        return before, float(self.t_i[i])

    def step(
        self, actions: np.ndarray, order: list[int] | None = None
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Apply one action per agent and return (states, rewards, info).

        Agents act in ``order`` (random order by default, as in Algorithm 1),
        each observing the updated environment left by the previous one.
        Illegal actions are treated as no-ops with zero reward.
        """
        actions = np.asarray(actions).astype(int)
        rewards = np.zeros(self.m)
        order = list(range(self.m)) if order is None else order
        for i in order:
            a = int(actions[i])
            if a < 0 or not self.legal_actions(i)[a]:
                continue
            before, after = self.apply_action(i, a)
            rewards[i] = before - after
        info = {"T": float(np.mean(self.t_i)), "plan": self.plan.copy()}
        return self.state(), rewards, info

    # ------------------------------------------------------------ incremental
    def _refresh_vehicle(self, i: int) -> None:
        mu, w = self.sc.mu_v[i], self.w_v[i]
        self.t_v[i] = np.inf if w >= mu else 1.0 / (mu - w)
        self._refresh_agent_time(i)

    def _refresh_edge(self, edge: int) -> None:
        w, cap = self.w_e[edge], self.cap[edge]
        if w >= cap:
            self.t_e[edge] = np.inf
        else:
            mu_e = self.sc.mu_e[edge]
            self.t_e[edge] = (
                erlang_c(self.sc.n_proc, w / cap) / (cap - w) + 1.0 / mu_e
            )
        for i, slot in self.vehicles_by_edge[edge]:
            self.t_off[i, slot] = (
                self.t_e[edge] + self.sc.b[i] / self.sc.rate[i, slot]
            )
            self._refresh_agent_time(i)

    def _refresh_agent_time(self, i: int) -> None:
        comp = self.plan[i]
        stacked = np.concatenate(([self.t_v[i]], self.t_off[i]))
        active = comp > 1e-12
        if not np.any(active):
            self.t_i[i] = 0.0
            return
        if self.mode == "paper_literal":
            values = np.where(active, comp * stacked, 0.0)
        elif self.mode == "fraction":
            values = np.where(active, (comp / self.sc.lam[i]) * stacked, 0.0)
        else:  # parallel_max
            values = np.where(active, stacked, 0.0)
        self.t_i[i] = float(values.max())

    # ------------------------------------------------------------------ checks
    def full_response_time(self) -> tuple[float, np.ndarray]:
        """Recompute T from scratch (used by tests to validate the incremental path)."""
        from ..metrics import system_response_time

        return system_response_time(self.sc, self.plan, mode=self.mode)
