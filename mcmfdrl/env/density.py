"""Edge vehicle density (paper Sec. IV-A, Algorithm 2, Eq. 17).

``p_ej = m_ej / n_ej``: number of vehicles divided by number of edges inside a
circle of radius ``D`` centred on edge ``ej``.  The ratio, not the raw count,
makes the feature comparable across areas of different size.
"""

from __future__ import annotations

import numpy as np

__all__ = ["edge_vehicle_density"]


def edge_vehicle_density(
    edge_pos: np.ndarray,
    vehicle_pos: np.ndarray,
    radius_m: float,
) -> np.ndarray:
    """Return the density value for every edge, shape ``(N,)``."""
    if radius_m <= 0:
        raise ValueError("density radius must be positive")

    ev = np.linalg.norm(edge_pos[:, None, :] - vehicle_pos[None, :, :], axis=2)
    ee = np.linalg.norm(edge_pos[:, None, :] - edge_pos[None, :, :], axis=2)

    n_vehicles = (ev <= radius_m).sum(axis=1).astype(float)
    n_edges = (ee <= radius_m).sum(axis=1).astype(float)  # includes the edge itself
    return n_vehicles / np.maximum(n_edges, 1.0)
