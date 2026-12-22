"""Performance metrics: per-vehicle and system average response time.

Eq. (11) in the paper writes ``t_i = max(o_i0 * t_vi, o_i1 * t_{vi,e1}, ...)``.
That product mixes tasks/s with seconds, so its dimension is a queue length, not
a time.  Rather than silently pick one reading, the computation supports three
modes and the choice is recorded in ``config/default.yaml``:

``fraction``      ``max_j (o_ij / lambda_i) * t_ij`` -- normalised back to seconds
``paper_literal`` ``max_j o_ij * t_ij``             -- exactly as printed
``parallel_max``  ``max_j t_ij`` over components with ``o_ij > 0`` -- the
                  physically consistent reading (task parts run in parallel and
                  the task finishes when the slowest part does)
"""

from __future__ import annotations

import numpy as np

from .env.queueing import edge_response_time, vehicle_response_time
from .env.scenario import Scenario

__all__ = [
    "COMPONENT_MODES",
    "plan_loads",
    "component_times",
    "vehicle_times",
    "system_response_time",
]

COMPONENT_MODES = ("fraction", "paper_literal", "parallel_max")


def plan_loads(scenario: Scenario, plan: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate a plan into per-vehicle and per-edge loads (task/s)."""
    plan = np.asarray(plan, dtype=float)
    if plan.shape != (scenario.m_vehicles, scenario.c + 1):
        raise ValueError(
            f"plan must have shape {(scenario.m_vehicles, scenario.c + 1)}, got {plan.shape}"
        )
    if np.any(plan < -1e-9):
        raise ValueError("offloaded volume cannot be negative (constraint C1)")

    w_v = plan[:, 0].copy()
    w_e = np.zeros(scenario.n_edges)
    for k in range(scenario.c):
        np.add.at(w_e, scenario.conn[:, k], plan[:, k + 1])
    return w_v, w_e


def component_times(
    scenario: Scenario, plan: np.ndarray
) -> dict[str, np.ndarray]:
    """Response time of every execution component.

    Returns ``t_v`` (M,), ``t_e`` (N,), ``t_off`` (M, c) where ``t_off`` already
    includes the uplink transmission time (Eq. 12).
    """
    w_v, w_e = plan_loads(scenario, plan)

    t_v = np.empty(scenario.m_vehicles)
    for i in range(scenario.m_vehicles):
        try:
            t_v[i] = vehicle_response_time(scenario.mu_v[i], w_v[i])
        except ValueError:
            t_v[i] = np.inf

    t_e = np.empty(scenario.n_edges)
    for j in range(scenario.n_edges):
        try:
            t_e[j] = edge_response_time(
                scenario.n_proc, scenario.mu_e[j], w_e[j]
            )
        except ValueError:
            t_e[j] = np.inf

    t_off = t_e[scenario.conn] + scenario.b[:, None] / scenario.rate
    return {"t_v": t_v, "t_e": t_e, "t_off": t_off, "w_v": w_v, "w_e": w_e}


def vehicle_times(
    scenario: Scenario,
    plan: np.ndarray,
    components: dict[str, np.ndarray],
    mode: str = "fraction",
) -> np.ndarray:
    """Eq. (11) under the selected dimensional convention; shape ``(M,)``."""
    if mode not in COMPONENT_MODES:
        raise ValueError(f"unknown response_time_mode: {mode!r}")

    plan = np.asarray(plan, dtype=float)
    stacked = np.concatenate(
        [components["t_v"][:, None], components["t_off"]], axis=1
    )  # (M, c+1), column 0 = local

    active = plan > 1e-12
    with np.errstate(invalid="ignore"):
        if mode == "paper_literal":
            values = np.where(active, plan * stacked, 0.0)
        elif mode == "fraction":
            values = np.where(active, (plan / scenario.lam[:, None]) * stacked, 0.0)
        else:  # parallel_max
            values = np.where(active, stacked, 0.0)
    return values.max(axis=1)


def system_response_time(
    scenario: Scenario, plan: np.ndarray, mode: str = "fraction"
) -> tuple[float, np.ndarray]:
    """Eq. (13): ``T = (1/M) sum_i t_i``; also returns the per-vehicle vector."""
    components = component_times(scenario, plan)
    t_i = vehicle_times(scenario, plan, components, mode=mode)
    return float(np.mean(t_i)), t_i
