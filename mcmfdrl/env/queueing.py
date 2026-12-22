"""Queueing models for the MCM-FDRL VEC system (paper Sec. III-B).

Unit convention
---------------
* bandwidth      : bit
* cpu frequency  : cycle/s (Hz)
* task size      : bit;  ``s`` = cycle/bit
* service rate   : task/s
* load (w)       : task/s
* response time  : s

Every formula below is referenced to the equation numbers of:
X. Chen et al., "Multi-Agent Collaboration for Vehicular Task Offloading
Using Federated Deep Reinforcement Learning", IEEE TMC 24(9), 2025.
"""

from __future__ import annotations

import math

__all__ = [
    "vehicle_service_rate",
    "edge_service_rate_per_processor",
    "load_rate",
    "vehicle_response_time",
    "erlang_c",
    "edge_response_time",
    "transmission_time",
    "offload_response_time",
]


def vehicle_service_rate(f_v_hz: float, task_bits: float, cycles_per_bit: float) -> float:
    """Eq. (4): ``mu_vi = f_vi / (b_i * s_i)``, in task/s."""
    if f_v_hz <= 0:
        raise ValueError("vehicle cpu frequency must be positive")
    if task_bits <= 0 or cycles_per_bit <= 0:
        raise ValueError("task size and cycles-per-bit must be positive")
    return f_v_hz / (task_bits * cycles_per_bit)


def edge_service_rate_per_processor(
    f_e_hz: float, mean_task_bits: float, cycles_per_bit: float
) -> float:
    """Eq. (7): ``mu_ej = f_ej / (b_bar * s)``, in task/s per processor.

    The paper uses the *expected* task size ``b_bar`` here (historical
    average), not the size of the task being scheduled.
    """
    if f_e_hz <= 0:
        raise ValueError("edge cpu frequency must be positive")
    if mean_task_bits <= 0 or cycles_per_bit <= 0:
        raise ValueError("mean task size and cycles-per-bit must be positive")
    return f_e_hz / (mean_task_bits * cycles_per_bit)


def load_rate(load: float, service_rate: float) -> float:
    """Eq. (5) / Eq. (8) for a single server: ``rho = w / mu``."""
    if service_rate <= 0:
        raise ValueError("service rate must be positive")
    return load / service_rate


def vehicle_response_time(mu_v: float, w_v: float) -> float:
    """Eq. (6): M/M/1 sojourn time ``t_vi = 1 / (mu_vi - w_vi)``.

    Raises ``ValueError`` when the queue is unstable (``w_vi >= mu_vi``),
    which corresponds to constraint C3 (``rho_vi < 1``) being violated.
    """
    slack = mu_v - w_v
    if slack <= 0:
        raise ValueError(
            f"unstable vehicle queue: w={w_v:.6g} >= mu={mu_v:.6g} (violates C3)"
        )
    return 1.0 / slack


def erlang_c(n: int, rho: float) -> float:
    """Eq. (10): probability that an arrival has to wait, M/M/n.

    ``C(n, rho) = [(n*rho)^n / n! * 1/(1-rho)] /
                  [sum_{k=0}^{n-1} (n*rho)^k / k! + (n*rho)^n / n! * 1/(1-rho)]``

    Implemented in the log domain so that ``rho -> 1`` does not overflow and
    ``n = 1`` degenerates exactly to the M/M/1 result ``C = rho``.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if rho < 0.0:
        raise ValueError("rho must be >= 0")
    if rho == 0.0:
        return 0.0
    if rho >= 1.0:
        # Saturated or unstable: every arrival waits (limit value).
        return 1.0

    log_nr = math.log(n * rho)
    # log of the "all servers busy" numerator term
    log_num = n * log_nr - math.lgamma(n + 1) - math.log1p(-rho)

    # log of the Erlang-B style partial sum sum_{k=0}^{n-1} (n*rho)^k / k!
    terms = [k * log_nr - math.lgamma(k + 1) for k in range(n)]
    peak = max(terms)
    log_sum = peak + math.log(math.fsum(math.exp(t - peak) for t in terms))

    # C = A / (S + A) computed as exp(logA - logaddexp(logA, logS))
    peak2 = max(log_num, log_sum)
    log_den = peak2 + math.log(math.exp(log_num - peak2) + math.exp(log_sum - peak2))
    return math.exp(log_num - log_den)


def edge_response_time(n: int, mu_e: float, w_e: float) -> float:
    """Eq. (9): M/M/n sojourn time, ``C(n,rho)/(n*mu_e - w_e) + 1/mu_e``.

    ``mu_e`` is the per-processor service rate (Eq. 7), so the edge capacity
    is ``n * mu_e``.  Raises ``ValueError`` when ``w_e >= n * mu_e``
    (constraint C4 violated).
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if mu_e <= 0:
        raise ValueError("edge service rate must be positive")
    capacity = n * mu_e
    if w_e >= capacity:
        raise ValueError(
            f"unstable edge queue: w={w_e:.6g} >= n*mu={capacity:.6g} (violates C4)"
        )
    rho = w_e / capacity
    return erlang_c(n, rho) / (capacity - w_e) + 1.0 / mu_e


def transmission_time(task_bits: float, rate_bps: float) -> float:
    """Uplink transmission time ``b_i / rt_ij`` (second term of Eq. 12)."""
    if rate_bps <= 0:
        raise ValueError("transmission rate must be positive")
    return task_bits / rate_bps


def offload_response_time(
    n: int, mu_e: float, w_e: float, task_bits: float, rate_bps: float
) -> float:
    """Eq. (12): ``t_{vi,ej} = t_ej + b_i / rt_ij``."""
    return edge_response_time(n, mu_e, w_e) + transmission_time(task_bits, rate_bps)
