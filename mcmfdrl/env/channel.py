"""V2I channel model (paper Sec. III-A, Eq. 2)."""

from __future__ import annotations

import math

__all__ = [
    "dbm_to_mw",
    "shannon_rate_bps",
    "nearest_edges",
]


def dbm_to_mw(power_dbm: float) -> float:
    """Convert dBm to milliwatt (linear power)."""
    return 10.0 ** (power_dbm / 10.0)


def shannon_rate_bps(
    bandwidth_hz: float,
    tx_power_dbm: float,
    distance_m: float,
    path_loss_exponent: float,
    noise_dbm: float,
) -> float:
    """Eq. (2): ``rt_ij = B * log2(1 + P * d_ij^(-alpha) / sigma^2)``.

    ``P`` and ``sigma^2`` are given in dBm in the paper's setup, so they are
    converted to linear (mW) before forming the SNR.  The distance decay
    ``d^(-alpha)`` is the power gain of the V2I link.
    """
    if bandwidth_hz <= 0:
        raise ValueError("bandwidth must be positive")
    if distance_m <= 0:
        raise ValueError("distance must be positive")
    if path_loss_exponent <= 0:
        raise ValueError("path loss exponent must be positive")

    rx_power_mw = dbm_to_mw(tx_power_dbm) * distance_m ** (-path_loss_exponent)
    noise_mw = dbm_to_mw(noise_dbm)
    snr = rx_power_mw / noise_mw
    return bandwidth_hz * math.log2(1.0 + snr)


def nearest_edges(distances, c: int) -> list[int]:
    """Pick the ``c`` edges with the best (shortest) distance.

    The paper connects each vehicle to the ``c`` edges offering the best
    transmission rate, which under a fixed ``B``/``P``/``alpha`` is
    equivalent to the ``c`` nearest ones.
    """
    if c < 1:
        raise ValueError("c must be >= 1")
    if c > len(distances):
        raise ValueError(f"cannot connect to {c} edges, only {len(distances)} available")
    order = sorted(range(len(distances)), key=lambda j: (distances[j], j))
    return order[:c]
