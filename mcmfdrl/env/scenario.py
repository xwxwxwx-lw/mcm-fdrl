"""Scene construction (paper Sec. V-A).

Uniform samples and prepared Shanghai snapshots share the same link, density
and service models. All positions are in metres inside a square.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import DEFAULT_CONFIG_PATH
from .channel import nearest_edges, shannon_rate_bps
from .density import edge_vehicle_density
from .queueing import edge_service_rate_per_processor, vehicle_service_rate

__all__ = ["Scenario", "build_scenario", "initial_plan"]

# Upper bound on the local load rate rho_vi we are willing to sample (constraint C3).
_MAX_LOCAL_UTILISATION = 0.95


@dataclass(frozen=True)
class Scenario:
    """A static VEC snapshot: positions, links, and hardware parameters."""

    name: str
    size_m: float
    n_edges: int
    m_vehicles: int
    c: int
    n_proc: int

    edge_pos: np.ndarray      # (N, 2)
    vehicle_pos: np.ndarray   # (M, 2)
    conn: np.ndarray          # (M, c) edge indices, nearest first
    dist: np.ndarray          # (M, c) metres
    rate: np.ndarray          # (M, c) bit/s

    f_v: np.ndarray           # (M,) Hz
    f_e: np.ndarray           # (N,) Hz per processor
    lam: np.ndarray           # (M,) task/s
    b: np.ndarray             # (M,) bit
    s: float                  # cycle/bit

    mu_v: np.ndarray          # (M,) task/s
    mu_e: np.ndarray          # (N,) task/s per processor
    density: np.ndarray       # (N,) vehicles per edge within radius D
    edge_ids: tuple[str, ...] = ()
    vehicle_ids: tuple[str, ...] = ()

    @property
    def edge_capacity(self) -> np.ndarray:
        """Total task/s each edge can serve: ``n * mu_e`` (Eqs. 8-9)."""
        return self.n_proc * self.mu_e

    def __post_init__(self) -> None:  # cheap shape/consistency guards
        assert self.conn.shape == (self.m_vehicles, self.c)
        assert self.rate.shape == self.dist.shape == self.conn.shape
        assert np.all(self.lam > 0) and np.all(self.lam < self.mu_v)


def _shanghai_snapshot(data: dict[str, Any], area: dict[str, Any] | None) -> dict[str, Any]:
    """Resolve one unambiguous entry from the same manifest for every method."""
    directory = Path(data.get("processed_dir", "data/processed"))
    path = DEFAULT_CONFIG_PATH.parents[1] / directory / "scenarios.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run python -m scripts.prepare_data first.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("version") != 1 or manifest.get("source") != "shanghai_telecom_taxi":
        raise ValueError(f"Unsupported Shanghai scenario file: {path}")
    scene_id = data.get("scenario_id")
    if scene_id is None and area is None:
        raise ValueError("Set data.scenario_id or supply an area for Shanghai data")
    matches = manifest["scenarios"]
    if scene_id is not None:
        matches = [sc for sc in matches if sc["scenario_id"] == scene_id]
    if area is not None:
        shape = (area["size_m"], area["n_edges"], area["m_vehicles"])
        matches = [sc for sc in matches
                   if (sc["area_m"], sc["n_edges"], sc["m_vehicles"]) == shape]
    if len(matches) != 1:
        raise ValueError(f"Expected one Shanghai scenario for id={scene_id!r}, area={area}, "
                         f"found {len(matches)} in {path}")
    snapshot = matches[0]
    for field in ("area_m", "n_edges", "m_vehicles"):
        value = snapshot[field]
        if (not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0
                or (field != "area_m" and int(value) != value)):
            raise ValueError(f"Invalid {field} in {snapshot['scenario_id']}")
    seed = snapshot["seed"]
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"Invalid seed in {snapshot['scenario_id']}")
    return snapshot


def _positions(snapshot: dict[str, Any], kind: str, count: int) -> np.ndarray:
    ids = snapshot[kind + "s"]
    pos = np.asarray(snapshot[kind + "_pos"], dtype=float)
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(f"Missing or duplicate {kind} IDs in {snapshot['scenario_id']}")
    if (pos.shape != (count, 2) or not np.isfinite(pos).all()
            or np.any(pos < 0) or np.any(pos > snapshot["area_m"])):
        raise ValueError(f"Invalid {kind} positions in {snapshot['scenario_id']}")
    return pos


def build_scenario(
    config: dict[str, Any],
    area: dict[str, Any] | None = None,
    seed: int = 0,
    name: str | None = None,
) -> Scenario:
    """Build a uniform scenario or a fixed Shanghai snapshot.

    With data.source=shanghai, select by data.scenario_id or exact area/N/M.
    The saved seed fixes hardware and task draws independently of caller seeds.
    """
    data = config.get("data", {})
    source = data.get("source", "synthetic_uniform")
    snapshot = None
    if source == "shanghai":
        snapshot = _shanghai_snapshot(data, area)
        seed = snapshot["seed"]
        area = {"name": snapshot["scenario_id"], "size_m": snapshot["area_m"],
                "n_edges": snapshot["n_edges"], "m_vehicles": snapshot["m_vehicles"]}
    elif source != "synthetic_uniform":
        raise ValueError(f"Unknown data.source: {source!r}")
    if area is None:
        raise ValueError("An area is required for synthetic_uniform")
    rng = np.random.default_rng(seed)

    size_m = float(area["size_m"])
    n_edges = int(area["n_edges"])
    m_vehicles = int(area["m_vehicles"])
    c = int(config["scenarios"]["connected_edges"])
    n_proc = int(config["edges"]["processors"])

    if c > n_edges:
        raise ValueError(f"cannot connect each vehicle to c={c} edges out of {n_edges}")

    if snapshot is None:
        edge_pos = rng.uniform(0.0, size_m, size=(n_edges, 2))
        vehicle_pos = rng.uniform(0.0, size_m, size=(m_vehicles, 2))
    else:
        edge_pos = _positions(snapshot, "edge", n_edges)
        vehicle_pos = _positions(snapshot, "vehicle", m_vehicles)

    delta = vehicle_pos[:, None, :] - edge_pos[None, :, :]
    full_dist = np.linalg.norm(delta, axis=2) + 1e-9

    conn = np.array([nearest_edges(full_dist[i], c) for i in range(m_vehicles)], dtype=int)
    dist = np.take_along_axis(full_dist, conn, axis=1)

    channel = config["channel"]
    rate = np.vectorize(
        lambda d: shannon_rate_bps(
            channel["bandwidth_hz"],
            channel["tx_power_dbm"],
            d,
            channel["path_loss_exponent"],
            channel["noise_dbm"],
        )
    )(dist)

    v_lo, v_hi = config["vehicles"]["cpu_hz"]
    e_lo, e_hi = config["edges"]["cpu_hz_per_processor"]
    f_e = rng.uniform(e_lo, e_hi, size=n_edges)

    lam_value = float(config["tasks"]["arrival_rate"])
    lam = np.full(m_vehicles, lam_value)

    b_lo, b_hi = config["tasks"]["input_bits"]
    s = float(config["tasks"]["cycles_per_bit"])

    # Constraint C3 (rho_vi < 1) has to hold for the all-local plan, otherwise the
    # initial state is already illegal.  The paper never says how it guarantees
    # this -- with f_v in [1,2] GHz and b_i in [10,20] Mbit, mu_v = f/(b*s) can
    # drop to 0.5 task/s, below lambda = 0.7.  We therefore rejection-sample the
    # pair (f_v, b_i) until utilisation stays under _MAX_LOCAL_UTILISATION; this
    # truncates the tails of both ranges (documented deviation).
    f_v = np.empty(m_vehicles)
    b = np.empty(m_vehicles)
    mu_v = np.empty(m_vehicles)
    for i in range(m_vehicles):
        for _ in range(10000):
            f_try = rng.uniform(v_lo, v_hi)
            b_try = rng.uniform(b_lo, b_hi)
            mu_try = vehicle_service_rate(f_try, b_try, s)
            if mu_try > lam_value / _MAX_LOCAL_UTILISATION:
                break
        else:  # pragma: no cover - only if the config is self-inconsistent
            raise RuntimeError("could not sample a vehicle satisfying C3")
        f_v[i], b[i], mu_v[i] = f_try, b_try, mu_try
    b_bar = float(np.mean(b))
    mu_e = np.array(
        [edge_service_rate_per_processor(f_e[j], b_bar, s) for j in range(n_edges)]
    )

    density = edge_vehicle_density(
        edge_pos, vehicle_pos, float(config["density"]["radius_m"])
    )

    return Scenario(
        name=name or area.get("name", "custom"),
        size_m=size_m,
        n_edges=n_edges,
        m_vehicles=m_vehicles,
        c=c,
        n_proc=n_proc,
        edge_pos=edge_pos,
        vehicle_pos=vehicle_pos,
        conn=conn,
        dist=dist,
        rate=rate,
        f_v=f_v,
        f_e=f_e,
        lam=lam,
        b=b,
        s=s,
        mu_v=mu_v,
        mu_e=np.maximum(mu_e, 1e-9),
        density=density,
        edge_ids=tuple(snapshot["edges"]) if snapshot is not None else (),
        vehicle_ids=tuple(snapshot["vehicles"]) if snapshot is not None else (),
    )


def initial_plan(scenario: Scenario, mode: str = "all_local") -> np.ndarray:
    """Return an ``(M, c+1)`` offloading plan satisfying ``sum_j o_ij = lambda_i``.

    Column 0 is local execution, columns 1..c follow ``scenario.conn`` ordering.
    """
    m, c = scenario.m_vehicles, scenario.c
    plan = np.zeros((m, c + 1))
    if mode == "all_local":
        plan[:, 0] = scenario.lam
    elif mode == "uniform":
        plan[:, :] = scenario.lam[:, None] / (c + 1)
    else:
        raise ValueError(f"unknown initial plan mode: {mode!r}")
    return plan
