"""Unit tests use tiny generated inputs and never need downloaded source data."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from openpyxl import Workbook

from mcmfdrl.env import scenario as scenario_module
from mcmfdrl.env.scenario import build_scenario
from mcmfdrl.config import load_config
from mcmfdrl.env.vec_env import VECEnv
from scripts.prepare_data import (
    ROOT, M_PER_DEG, project, read_edges, read_vehicles, sample_scenarios, write_processed,
)

BOUNDS = [120.8, 122.2, 30.6, 31.9]


def test_read_edges_streams_sheets_filters_and_deduplicates(tmp_path):
    path = tmp_path / "telecom.xlsx"
    book = Workbook()
    first = book.active
    first.append(["month", "date", "start time", "end time",
                  "location(latitude/lontitude)", "user id"])
    first.append([201406, 1, None, None, "31.2/121.4", "ignored"])
    first.append([201406, 1, None, None, "31.2/121.4", "duplicate"])
    first.append([201406, 1, None, None, "121.4/31.2", "reversed"])
    first.append([201406, 1, None, None, None, "missing"])
    first.append([201406, 1, None, None, "40/125", "outside"])
    second = book.create_sheet("second")
    second.append(["month", "date", "start time", "end time",
                   "location(latitude/lontitude)", "user id", None, None])
    second.append([201406, 16, None, None, "31.3/121.5", "ignored", None, None])
    book.save(path)
    book.close()

    edges, stats = read_edges(path, BOUNDS)
    assert len(edges) == 2
    assert edges == [("e0001", 121.4, 31.2), ("e0002", 121.5, 31.3)]
    assert stats["sheets"] == {"Sheet": 5, "second": 1}
    assert (stats["rows"], stats["missing"], stats["outside"], stats["unique"]) == (
        6, 1, 2, 2
    )
    assert stats["reporting_dates"] == ["20140601", "20140616"]


def test_read_vehicles_uses_inclusive_window_and_deterministic_nearest(tmp_path):
    taxi = tmp_path / "taxi"
    taxi.mkdir()
    (taxi / "Taxi_7").write_text(
        "7,2007-02-20 22:49:59,121.4,31.2,0,0,0\n"
        "7,2007-02-20 22:50:00,121.41,31.21,0,0,0\n"
        "7,2007-02-20 22:59:59,121.42,31.22,0,0,0\n"
        "7,2007-02-20 23:00:01,121.43,31.23,0,0,0\n"
        "7,2007-02-20 23:10:00,121.44,31.24,0,0,0\n"
        "8,2007-02-20 23:00:00,123.0,31.2,0,0,0\n"
        "bad,row\n",
        encoding="utf-8",
    )
    (taxi / "README").write_text("ignored", encoding="utf-8")

    vehicles, stats = read_vehicles(taxi, BOUNDS, datetime(2007, 2, 20, 23), 10)
    assert vehicles == [
        ("7", 121.42, 31.22, "2007-02-20 22:59:59")
    ]  # equidistant tie goes to earlier observation
    assert stats["files"] == 1
    assert stats["rows"] == 7
    assert stats["in_window"] == 4
    assert stats["outside"] == 1
    assert stats["invalid"] == 1


def test_sample_scenarios_is_reproducible_and_keeps_points_inside_boxes():
    edges = [(f"e{i}", 121.40 + i * .002, 31.20 + (i % 3) * .002)
             for i in range(20)]
    vehicles = [(f"v{i}", 121.40 + (i % 8) * .002, 31.20 + (i % 5) * .002,
                 "2007-02-20 23:00:00") for i in range(40)]
    area = {"size_m": 1000, "n_edges": 4, "m_vehicles": 8, "repeats": 3}
    first = sample_scenarios(edges, vehicles, area, 21, [121.41, 31.21], 250)
    second = sample_scenarios(edges, vehicles, area, 21, [121.41, 31.21], 250)
    assert first == second
    assert [scene["m_vehicles"] for scene in first] == [7, 8, 9]
    assert len({scene["scenario_id"] for scene in first}) == 3
    for scene in first:
        for positions in (scene["edge_pos"], scene["vehicle_pos"]):
            assert np.asarray(positions).shape[1:] == (2,)
            assert np.all((0 <= np.asarray(positions)) & (np.asarray(positions) <= 1000))


def test_write_processed_exports_csv_and_json(tmp_path):
    directory = tmp_path / "processed"
    manifest = {"version": 1, "source": "shanghai_telecom_taxi", "scenarios": []}
    write_processed(directory, [("e0001", 121.4, 31.2)],
                    [("v1", 121.5, 31.3, "2007-02-20 23:00:00")], manifest)
    with (directory / "edges.csv").open(encoding="utf-8", newline="") as stream:
        assert list(csv.reader(stream)) == [["edge_id", "lon", "lat"],
                                             ["e0001", "121.4", "31.2"]]
    with (directory / "vehicles.csv").open(encoding="utf-8", newline="") as stream:
        assert list(csv.reader(stream))[0] == ["vehicle_id", "lon", "lat", "time"]
    assert json.loads((directory / "scenarios.json").read_text(encoding="utf-8")) == manifest


def test_shanghai_scenarios_are_selected_from_one_shared_manifest(tmp_path, monkeypatch):
    project = tmp_path / "project"
    config_dir = project / "config"
    config_dir.mkdir(parents=True)
    (config_dir / "default.yaml").write_text("", encoding="utf-8")
    processed = project / "data" / "processed"
    processed.mkdir(parents=True)
    scene = {
        "scenario_id": "1000-03", "area_m": 1000, "n_edges": 4, "m_vehicles": 5,
        "seed": 42, "edges": ["e1", "e2", "e3", "e4"],
        "edge_pos": [[100, 100], [900, 100], [100, 900], [900, 900]],
        "vehicles": [f"v{i}" for i in range(5)],
        "vehicle_pos": [[200 + 30 * i, 250] for i in range(5)],
    }
    (processed / "scenarios.json").write_text(json.dumps({
        "version": 1, "source": "shanghai_telecom_taxi", "scenarios": [scene],
    }), encoding="utf-8")
    monkeypatch.setattr(scenario_module, "DEFAULT_CONFIG_PATH", config_dir / "default.yaml")
    config = {
        "data": {"source": "shanghai", "processed_dir": "data/processed",
                 "scenario_id": None},
        "scenarios": {"connected_edges": 2},
        "edges": {"processors": 4, "cpu_hz_per_processor": [2.5e9, 5e9]},
        "vehicles": {"cpu_hz": [1e9, 2e9]},
        "tasks": {"arrival_rate": .7, "input_bits": [10e6, 20e6], "cycles_per_bit": 100},
        "channel": {"bandwidth_hz": 1e6, "tx_power_dbm": 30,
                    "path_loss_exponent": 4, "noise_dbm": -100},
        "density": {"radius_m": 500},
    }
    area = {"name": "1000", "size_m": 1000, "n_edges": 4, "m_vehicles": 5}
    first = build_scenario(config, area, seed=1)
    second = build_scenario(config, area, seed=999)
    assert first.name == "1000-03"
    assert first.edge_ids == ("e1", "e2", "e3", "e4")
    assert first.vehicle_ids == tuple(scene["vehicles"])
    np.testing.assert_array_equal(first.edge_pos, second.edge_pos)
    np.testing.assert_array_equal(first.vehicle_pos, second.vehicle_pos)
    np.testing.assert_array_equal(first.f_v, second.f_v)
    with pytest.raises(ValueError, match="Expected one Shanghai scenario"):
        build_scenario(config, {**area, "m_vehicles": 6})


def test_default_data_source_preserves_synthetic_fallback():
    from mcmfdrl.config import load_config
    config = load_config()
    assert config["data"]["source"] == "synthetic_uniform"
    area = {"name": "tiny", "size_m": 500, "n_edges": 3, "m_vehicles": 3}
    old_call = build_scenario({key: value for key, value in config.items() if key != "data"},
                              area, seed=17)
    configured_call = build_scenario(config, area, seed=17)
    np.testing.assert_array_equal(old_call.edge_pos, configured_call.edge_pos)
    np.testing.assert_array_equal(old_call.vehicle_pos, configured_call.vehicle_pos)
    np.testing.assert_array_equal(old_call.f_v, configured_call.f_v)


@pytest.fixture
def shanghai_case(tmp_path, monkeypatch):
    project = tmp_path / "project"
    config_path = project / "config/default.yaml"
    config_path.parent.mkdir(parents=True)
    path = project / "data/processed/scenarios.json"
    path.parent.mkdir(parents=True)
    scene = {
        "scenario_id": "1000-03", "area_m": 1000, "n_edges": 4, "m_vehicles": 5,
        "seed": 42, "edges": ["e1", "e2", "e3", "e4"],
        "edge_pos": [[100, 100], [900, 100], [100, 900], [900, 900]],
        "vehicles": [f"v{i}" for i in range(5)],
        "vehicle_pos": [[200 + 30 * i, 250] for i in range(5)],
    }
    manifest = {"version": 1, "source": "shanghai_telecom_taxi", "scenarios": [scene]}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    config = load_config()
    config["data"]["source"] = "shanghai"
    area = {"size_m": 1000, "n_edges": 4, "m_vehicles": 5}
    monkeypatch.setattr(scenario_module, "DEFAULT_CONFIG_PATH", config_path)
    return config, area, manifest, path


def test_saved_scene_controls_every_array_and_environment(shanghai_case):
    config, area, manifest, _ = shanghai_case
    first = build_scenario(config, area, seed=1)
    second = build_scenario(config, area, seed=999)
    for field, value in vars(first).items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, getattr(second, field))
    expected = manifest["scenarios"][0]
    np.testing.assert_array_equal(first.edge_pos, expected["edge_pos"])
    np.testing.assert_array_equal(first.vehicle_pos, expected["vehicle_pos"])
    distances = np.linalg.norm(first.vehicle_pos[:, None] - first.edge_pos[None], axis=2)
    np.testing.assert_array_equal(first.conn, np.argsort(distances, axis=1)[:, :3])
    np.testing.assert_allclose(first.dist, np.take_along_axis(distances, first.conn, 1))
    assert np.all(first.lam / first.mu_v <= .95)
    assert np.all(np.isfinite(first.rate)) and np.all(first.rate > 0)
    assert np.unique(first.density).size > 1
    env = VECEnv(first, config)
    assert env.state().shape == (5, 18)
    assert np.isfinite(env.state()).all() and np.isfinite(env.t_i).all()


@pytest.mark.parametrize("absolute", [False, True])
def test_scene_id_loads_without_area_from_another_working_directory(
    shanghai_case, tmp_path, monkeypatch, absolute,
):
    config, _, _, path = shanghai_case
    config["data"]["scenario_id"] = "1000-03"
    if absolute:
        config["data"]["processed_dir"] = str(path.parent)
    monkeypatch.chdir(tmp_path)
    scene = build_scenario(config)
    assert (scene.name, scene.n_edges, scene.m_vehicles) == ("1000-03", 4, 5)


@pytest.mark.parametrize("case", ["missing", "version", "source", "ambiguous", "id", "no_selector"])
def test_shanghai_selection_fails_explicitly(shanghai_case, case):
    config, area, manifest, path = shanghai_case
    match = "Expected one Shanghai scenario"
    error = ValueError
    if case == "missing":
        path.unlink()
        error, match = FileNotFoundError, "scripts.prepare_data"
    else:
        if case in ("version", "source"):
            manifest[case] = "unsupported"
            match = "Unsupported Shanghai"
        elif case == "ambiguous":
            manifest["scenarios"].append(manifest["scenarios"][0].copy())
        elif case == "id":
            config["data"]["scenario_id"] = "absent"
        elif case == "no_selector":
            area = None
            match = "Set data.scenario_id"
        path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(error, match=match):
        build_scenario(config, area)


@pytest.mark.parametrize(("field", "value"), [
    ("edge_pos", [[0, 0]]),
    ("edge_pos", [[-1, 0]] * 4),
    ("edge_pos", [[1001, 0]] * 4),
    ("edge_pos", [[float("nan"), 0]] * 4),
    ("edges", ["e1"] * 4),
    ("vehicle_pos", [[0, float("inf")]] * 5),
    ("vehicles", ["v1"]),
    ("area_m", 0),
    ("n_edges", 4.5),
    ("m_vehicles", -1),
    ("seed", -1),
    ("seed", 2.5),
])
def test_invalid_saved_scene_is_rejected(shanghai_case, field, value):
    config, _, manifest, path = shanghai_case
    config["data"]["scenario_id"] = "1000-03"
    manifest["scenarios"][0][field] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        build_scenario(config)


def test_unknown_source_and_missing_synthetic_area_are_rejected():
    config = load_config()
    with pytest.raises(ValueError, match="area is required"):
        build_scenario(config)
    config["data"]["source"] = "typo"
    with pytest.raises(ValueError, match="Unknown data.source"):
        build_scenario(config, config["scenarios"]["areas"][0])


def test_projection_matches_east_and_north_distances():
    assert project(121.5, 31.25, 121.5, 31.25) == (0, 0)
    x, y = project(121.501, 31.251, 121.5, 31.25)
    assert x == pytest.approx(.001 * M_PER_DEG * np.cos(np.radians(31.25)))
    assert y == pytest.approx(.001 * M_PER_DEG)


def test_telecom_records_actual_time_range_and_bad_headers(tmp_path):
    path = tmp_path / "telecom.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.append(["month", "date", "start time", "end time",
                  "location(latitude/lontitude)", "user id"])
    sheet.append([201406, 1, datetime(2014, 5, 31, 23), datetime(2014, 6, 1, 1),
                  "31.2/121.4", "private"])
    sheet.append([201406, 2, datetime(2014, 6, 2), datetime(2014, 6, 3),
                  "unparseable", "private"])
    book.save(path)
    edges, stats = read_edges(path, BOUNDS)
    assert len(edges) == 1 and stats["invalid"] == 1
    assert stats["actual_times"]["start time"] == ["2014-05-31 23:00:00", "2014-06-02 00:00:00"]
    sheet.cell(1, 5).value = "wrong header"
    book.save(path)
    book.close()
    with pytest.raises(ValueError, match="unexpected telecom header"):
        read_edges(path, BOUNDS)


def test_taxi_bad_timestamps_nonfinite_coordinates_and_zero_window(tmp_path):
    (tmp_path / "Taxi_9").write_text(
        "9,bad time,121.4,31.2,0,0,0\n"
        "9,2007-02-20T23:00:00+08:00,121.4,31.2,0,0,0\n"
        "9,2007-02-20 23:00:00,nan,31.2,0,0,0\n"
        "9,2007-02-20 23:00:00,121.4,31.2,0,0,0\n"
        "9,2007-02-20 23:00:01,121.5,31.3,0,0,0\n", encoding="utf-8",
    )
    vehicles, stats = read_vehicles(tmp_path, BOUNDS, datetime(2007, 2, 20, 23), 0)
    assert vehicles == [("9", 121.4, 31.2, "2007-02-20 23:00:00")]
    assert stats["invalid"] == 2 and stats["outside"] == 1 and stats["in_window"] == 1
    with pytest.raises(ValueError, match="non-negative"):
        read_vehicles(tmp_path, BOUNDS, datetime(2007, 2, 20, 23), -1)
    with pytest.raises(FileNotFoundError, match="No Taxi_"):
        read_vehicles(tmp_path / "absent", BOUNDS, datetime(2007, 2, 20, 23), 10)


def test_serialization_failure_keeps_all_previous_outputs(tmp_path):
    for name in ("edges.csv", "vehicles.csv", "scenarios.json"):
        (tmp_path / name).write_text("previous", encoding="utf-8")
    with pytest.raises(ValueError):
        write_processed(tmp_path, [], [], {"not_finite": float("nan")})
    assert {path.name for path in tmp_path.iterdir()} == {
        "edges.csv", "vehicles.csv", "scenarios.json",
    }
    assert all(path.read_text(encoding="utf-8") == "previous" for path in tmp_path.iterdir())


@pytest.fixture
def cli_inputs(tmp_path):
    telecom = tmp_path / "telecom.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.append(["month", "date", "start time", "end time",
                  "location(latitude/lontitude)", "user id"])
    for i in range(25):
        lon, lat = 121.5 + (i % 5 - 2) * .0002, 31.25 + (i // 5 - 2) * .0002
        sheet.append([201406, 1, None, None, f"{lat}/{lon}", "unused"])
    book.save(telecom)
    book.close()
    taxi = tmp_path / "taxi"
    taxi.mkdir()
    for i in range(100):
        lon, lat = 121.5 + (i % 10 - 5) * .00002, 31.25 + (i // 10 - 5) * .00002
        (taxi / f"Taxi_{i}").write_text(
            f"{i},2007-02-20 23:00:00,{lon},{lat},0,0,0\n", encoding="utf-8",
        )
    return ["--telecom", str(telecom), "--taxi-dir", str(taxi),
            "--output-dir", str(tmp_path / "processed")]


def run_cli(args):
    return subprocess.run(
        [sys.executable, "-B", "-m", "scripts.prepare_data", *args], cwd=ROOT,
        capture_output=True, text=True, encoding="utf-8", timeout=60,
    )


def test_cli_end_to_end_dry_run_repeatability_and_infeasible_preservation(cli_inputs):
    output = Path(cli_inputs[-1])
    result = run_cli([*cli_inputs, "--dry-run"])
    assert result.returncode == 0, result.stderr
    assert not output.exists()
    result = run_cli(cli_inputs)
    assert result.returncode == 0, result.stderr
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    manifest = json.loads(before["scenarios.json"])
    assert manifest["telecom"]["rows"] == manifest["telecom"]["unique"] == 25
    assert manifest["taxi"]["files"] == manifest["taxi"]["unique"] == 100
    assert len(manifest["scenarios"]) == 15
    for offset, (size, n, counts) in enumerate([
        (1000, 4, range(18, 23)), (1500, 9, range(43, 48)), (2000, 16, range(78, 83)),
    ]):
        scenes = manifest["scenarios"][offset * 5:(offset + 1) * 5]
        assert [sc["m_vehicles"] for sc in scenes] == list(counts)
        assert all(sc["area_m"] == size and sc["n_edges"] == n for sc in scenes)
        assert all(len(set(sc["edges"])) == n for sc in scenes)
        assert all(len(set(sc["vehicles"])) == sc["m_vehicles"] for sc in scenes)
    result = run_cli(cli_inputs)
    assert result.returncode == 0, result.stderr
    assert before == {path.name: path.read_bytes() for path in output.iterdir()}
    result = run_cli([*cli_inputs, "--time", "2007-02-21 23:00:00"])
    assert result.returncode != 0 and "No distinct" in result.stderr
    assert before == {path.name: path.read_bytes() for path in output.iterdir()}


@pytest.mark.parametrize("args", [
    ["--window-minutes", "-1"], ["--grid-step-m", "0"], ["--seed", "-1"],
    ["--scenarios-per-area", "6"], ["--areas", "1000", "1000"], ["--time", "invalid"],
])
def test_cli_rejects_invalid_arguments_without_writing(tmp_path, args):
    output = tmp_path / "processed"
    result = run_cli(["--output-dir", str(output), *args])
    assert result.returncode == 2
    assert not output.exists()


def test_direct_script_execution_supports_help():
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/prepare_data.py"), "--help"],
        cwd=ROOT.parent, capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "--window-minutes" in result.stdout
