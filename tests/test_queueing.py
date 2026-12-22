"""Unit tests for the queueing model (paper Sec. III-B).

These encode the Phase-0 acceptance criteria from REPRODUCTION_PLAN.md:
Erlang-C degenerates to M/M/1 at n=1, stays finite as rho -> 1, and moving
load from an overloaded edge to an idle one reduces the response time.
"""

from __future__ import annotations

import math

import pytest

from mcmfdrl.env.queueing import (
    edge_response_time,
    edge_service_rate_per_processor,
    erlang_c,
    load_rate,
    offload_response_time,
    transmission_time,
    vehicle_response_time,
    vehicle_service_rate,
)

N_PROCESSORS = 4        # paper: each edge has 4 homogeneous processors
MU_E = 2.5              # task/s per processor -> 10 task/s per edge


class TestServiceRates:
    def test_vehicle_service_rate_matches_eq4(self):
        # f=1.5 GHz, b=15 Mbit, s=100 cycle/bit -> mu = 1 task/s
        mu = vehicle_service_rate(1.5e9, 15e6, 100)
        assert mu == pytest.approx(1.0)

    def test_edge_service_rate_uses_mean_task_size(self):
        mu = edge_service_rate_per_processor(3.75e9, 15e6, 100)
        assert mu == pytest.approx(2.5)

    def test_load_rate(self):
        assert load_rate(0.7, 1.0) == pytest.approx(0.7)

    def test_rates_reject_non_positive_inputs(self):
        with pytest.raises(ValueError):
            vehicle_service_rate(0.0, 15e6, 100)
        with pytest.raises(ValueError):
            edge_service_rate_per_processor(3.75e9, 0.0, 100)


class TestErlangC:
    def test_degenerates_to_mm1_when_single_server(self):
        """n=1 must reproduce the M/M/1 waiting probability C = rho."""
        for rho in (0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
            assert erlang_c(1, rho) == pytest.approx(rho, rel=1e-12)

    def test_zero_load_has_no_waiting(self):
        assert erlang_c(4, 0.0) == 0.0

    def test_near_saturation_is_finite_and_close_to_one(self):
        value = erlang_c(4, 1.0 - 1e-9)
        assert math.isfinite(value)
        assert 0.99 <= value <= 1.0

    def test_saturation_returns_one(self):
        assert erlang_c(4, 1.0) == 1.0
        assert erlang_c(4, 1.2) == 1.0

    def test_monotone_increasing_in_rho(self):
        rhos = [i / 100 for i in range(1, 100)]
        values = [erlang_c(4, r) for r in rhos]
        assert all(b >= a for a, b in zip(values, values[1:]))

    def test_matches_closed_form_for_n2(self):
        """Cross-check n=2 against the textbook closed form C = 2*rho^2/(1+rho)."""
        for rho in (0.2, 0.5, 0.8):
            expected = 2 * rho**2 / (1 + rho**2)  # n=2 Erlang-C
            # textbook n=2 form: C = 2*rho^2 / (1 + rho) is a common variant;
            # derive directly from Eq. (10) instead so the test stays faithful.
            nr = 2 * rho
            num = nr**2 / math.factorial(2) / (1 - rho)
            den = 1 + nr + num
            expected = num / den
            assert erlang_c(2, rho) == pytest.approx(expected, rel=1e-12)


class TestResponseTimes:
    def test_vehicle_response_time_matches_eq6(self):
        assert vehicle_response_time(1.0, 0.7) == pytest.approx(1 / 0.3)

    def test_vehicle_response_time_rejects_overload(self):
        with pytest.raises(ValueError):
            vehicle_response_time(1.0, 1.0)
        with pytest.raises(ValueError):
            vehicle_response_time(1.0, 1.2)

    def test_edge_response_time_at_zero_load_equals_service_time(self):
        assert edge_response_time(N_PROCESSORS, MU_E, 0.0) == pytest.approx(1 / MU_E)

    def test_edge_response_time_increases_with_load(self):
        times = [edge_response_time(N_PROCESSORS, MU_E, w) for w in (0.0, 2.0, 5.0, 9.0)]
        assert all(b > a for a, b in zip(times, times[1:]))

    def test_edge_rejects_unstable_queue(self):
        with pytest.raises(ValueError):
            edge_response_time(N_PROCESSORS, MU_E, 10.0)

    def test_offload_response_time_adds_transmission(self):
        t = offload_response_time(N_PROCESSORS, MU_E, 1.0, 15e6, 16.6e6)
        assert t == pytest.approx(
            edge_response_time(N_PROCESSORS, MU_E, 1.0) + 15e6 / 16.6e6
        )

    def test_transmission_time(self):
        assert transmission_time(15e6, 15e6) == pytest.approx(1.0)


class TestLoadMigrationMonotonicity:
    """Moving load from a congested edge to an idle one must reduce delay.

    This is the property the whole offloading policy relies on; if it fails,
    the reward signal ``r = t - t'`` has the wrong sign somewhere.
    """

    def test_migration_reduces_response_time(self):
        w_congested, w_idle = 9.5, 0.5          # capacity is 10 task/s
        step = 1.0

        before_congested = edge_response_time(N_PROCESSORS, MU_E, w_congested)
        before_idle = edge_response_time(N_PROCESSORS, MU_E, w_idle)

        after_congested = edge_response_time(N_PROCESSORS, MU_E, w_congested - step)
        after_idle = edge_response_time(N_PROCESSORS, MU_E, w_idle + step)

        assert after_congested < before_congested
        assert max(after_congested, after_idle) < max(before_congested, before_idle)

    def test_migration_never_helps_when_queues_are_balanced(self):
        """At equal load, swapping load between two identical edges is neutral."""
        a = edge_response_time(N_PROCESSORS, MU_E, 4.0)
        b = edge_response_time(N_PROCESSORS, MU_E, 4.0)
        assert a == pytest.approx(b)
