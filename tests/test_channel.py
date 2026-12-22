"""Unit tests for the V2I channel model (paper Sec. III-A, Eq. 2)."""

from __future__ import annotations

import math

import pytest

from mcmfdrl.env.channel import dbm_to_mw, nearest_edges, shannon_rate_bps

BANDWIDTH = 1e6          # 1 MHz
TX_POWER = 30            # dBm
ALPHA = 4
NOISE = -100             # dBm


class TestShannonRate:
    def test_matches_hand_computation(self):
        # SNR = 1000 mW * 100^-4 / 1e-10 mW = 1e5  ->  16.6096 Mbit/s
        rate = shannon_rate_bps(BANDWIDTH, TX_POWER, 100.0, ALPHA, NOISE)
        expected = BANDWIDTH * math.log2(1 + 1e5)
        assert rate == pytest.approx(expected, rel=1e-12)
        # spectral efficiency in bit/s/Hz, computed independently of the code path
        assert rate / BANDWIDTH == pytest.approx(16.6096549, rel=1e-7)

    def test_rate_decays_with_distance(self):
        rates = [
            shannon_rate_bps(BANDWIDTH, TX_POWER, d, ALPHA, NOISE)
            for d in (50.0, 100.0, 200.0, 400.0)
        ]
        assert all(b < a for a, b in zip(rates, rates[1:]))

    def test_rate_grows_with_tx_power(self):
        low = shannon_rate_bps(BANDWIDTH, 20.0, 100.0, ALPHA, NOISE)
        high = shannon_rate_bps(BANDWIDTH, 30.0, 100.0, ALPHA, NOISE)
        assert high > low

    def test_rate_is_positive_at_long_range(self):
        assert shannon_rate_bps(BANDWIDTH, TX_POWER, 5000.0, ALPHA, NOISE) > 0.0

    def test_rejects_bad_inputs(self):
        with pytest.raises(ValueError):
            shannon_rate_bps(BANDWIDTH, TX_POWER, 0.0, ALPHA, NOISE)
        with pytest.raises(ValueError):
            shannon_rate_bps(0.0, TX_POWER, 100.0, ALPHA, NOISE)

    def test_dbm_conversion(self):
        assert dbm_to_mw(30) == pytest.approx(1000.0)
        assert dbm_to_mw(-100) == pytest.approx(1e-10)


class TestNearestEdges:
    def test_selects_c_closest_in_order(self):
        distances = [300.0, 50.0, 800.0, 120.0, 200.0]
        assert nearest_edges(distances, 3) == [1, 3, 4]

    def test_raises_when_c_exceeds_available(self):
        with pytest.raises(ValueError):
            nearest_edges([10.0, 20.0], 3)

    def test_raises_on_non_positive_c(self):
        with pytest.raises(ValueError):
            nearest_edges([10.0, 20.0], 0)
