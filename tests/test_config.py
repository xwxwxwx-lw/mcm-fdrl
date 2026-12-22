"""Tests for config loading.

PyYAML's YAML 1.1 parser silently turns ``1.0e7`` into a *string* (exponents
need an explicit sign there), which later blows up as ``int + str`` deep inside
the simulator.  These tests pin the numeric types so the config cannot regress.
"""

from __future__ import annotations

import pytest

from mcmfdrl.config import DEFAULT_CONFIG_PATH, get_in, load_config, set_in


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_default_config_exists():
    assert DEFAULT_CONFIG_PATH.is_file()


def test_numeric_fields_are_numbers(cfg):
    numeric_keys = [
        "scenarios.connected_edges",
        "tasks.arrival_rate",
        "tasks.cycles_per_bit",
        "tasks.adjustment_ratio",
        "edges.processors",
        "channel.bandwidth_hz",
        "channel.tx_power_dbm",
        "channel.path_loss_exponent",
        "channel.noise_dbm",
        "density.radius_m",
        "dqn.gamma",
        "dqn.lr",
        "dqn.huber_delta",
        "training.episodes",
        "training.steps_per_episode",
        "training.federation_every",
        "runtime.threshold_tau",
    ]
    for key in numeric_keys:
        value = get_in(cfg, key)
        assert isinstance(value, (int, float)) and not isinstance(value, bool), (
            f"{key} should be numeric, got {type(value).__name__}: {value!r}"
        )


def test_ranges_are_numeric_pairs(cfg):
    for key in ("tasks.input_bits", "vehicles.cpu_hz", "edges.cpu_hz_per_processor"):
        lo, hi = get_in(cfg, key)
        assert isinstance(lo, (int, float)) and isinstance(hi, (int, float))
        assert lo < hi, f"{key} must be an increasing pair"


def test_paper_parameters_present(cfg):
    assert get_in(cfg, "tasks.arrival_rate") == 0.7
    assert get_in(cfg, "edges.processors") == 4
    assert get_in(cfg, "scenarios.connected_edges") == 3
    assert get_in(cfg, "channel.path_loss_exponent") == 4
    assert get_in(cfg, "training.federation_every") == 10
    assert get_in(cfg, "runtime.threshold_tau") == 0.03


def test_dotted_access_and_defaults(cfg):
    assert get_in(cfg, "dqn.hidden") == [128, 128]
    assert get_in(cfg, "does.not.exist", default="fallback") == "fallback"


def test_set_in_is_immutable(cfg):
    updated = set_in(cfg, "dqn.gamma", 0.5)
    assert get_in(updated, "dqn.gamma") == 0.5
    assert get_in(cfg, "dqn.gamma") != 0.5
