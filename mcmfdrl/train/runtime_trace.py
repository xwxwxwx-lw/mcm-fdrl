"""Optional queue, action and consistency measurements for one runtime rollout."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..env.vec_env import VECEnv


class RuntimeTrace:
    """Record the reset plan and completed joint steps, never a stop-only decision."""

    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []
        self._previous_plan: np.ndarray | None = None

    def record(self, env: VECEnv, actions: np.ndarray | None, t: float) -> None:
        full, vehicle_times = env.full_response_time()
        step = {
            "step": len(self.steps),
            "edge_load": env.w_e.tolist(),
            "edge_utilisation": (env.w_e / env.cap).tolist(),
            "edge_wait_s": (env.t_e - 1.0 / env.sc.mu_e).tolist(),
            "edge_response_s": env.t_e.tolist(),
            "vehicle_T": env.t_i.tolist(),
            "T_full": full,
            "T_abs_error": abs(full - t),
            "max_vehicle_abs_error": float(np.abs(vehicle_times - env.t_i).max()),
        }
        if actions is not None:
            # At most one request per vehicle. A successful move can earn zero
            # reward, while another vehicle's earlier move can invalidate a request.
            assert self._previous_plan is not None
            moved = (env.plan != self._previous_plan).any(axis=1)
            requested = actions >= 0
            edges = np.full(env.m, -1)
            edges[requested] = env.sc.conn[requested, actions[requested] // 2]
            step.update(
                requested_actions=actions.tolist(),
                requested_edges=edges.tolist(),
                executed_actions=np.where(moved, actions, -1).tolist(),
                executed_edges=np.where(moved, edges, -1).tolist(),
                rejected_vehicles=np.flatnonzero(requested & ~moved).tolist(),
            )
        self._previous_plan = env.plan.copy()
        self.steps.append(step)

    def report(self, env: VECEnv, times: list[float]) -> dict[str, Any]:
        """Use the first peak on ties. Jump steps refer to the destination plan."""
        utilisation = np.asarray([s["edge_utilisation"] for s in self.steps])
        step, edge = divmod(int(utilisation.argmax()), env.n)
        jumps = np.diff(times)
        increase = float(jumps.max(initial=0.0))
        summary = {
            "peak_edge_utilisation": float(utilisation[step, edge]),
            "peak_edge": edge,
            "peak_step": step,
            "wait_at_peak_s": self.steps[step]["edge_wait_s"][edge],
            "max_T_increase": increase,
            "max_T_increase_step": int(jumps.argmax()) + 1 if increase > 0 else None,
            "max_T_abs_error": max(s["T_abs_error"] for s in self.steps),
            "max_vehicle_abs_error": max(s["max_vehicle_abs_error"] for s in self.steps),
            "rejected": sum(len(s["rejected_vehicles"]) for s in self.steps[1:]),
        }
        return {
            "edge_capacity": env.cap.tolist(), "theta": env.theta.tolist(),
            "summary": summary, "steps": self.steps,
        }
