"""Prepare the local Shanghai position snapshots. Run python -m scripts.prepare_data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from openpyxl import load_workbook

# Match the existing scripts' support for both direct and module execution.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcmfdrl.config import DEFAULT_CONFIG_PATH, load_config

ROOT = DEFAULT_CONFIG_PATH.parents[1]
TELECOM = ROOT / "data/raw/telecom/dataset-telecom/data_6.1~6.30_.xlsx"
TAXI = ROOT / "data/raw/taxi/taxi/Taxi_070220"
EARTH_RADIUS_M = 6_371_000
M_PER_DEG = math.radians(1) * EARTH_RADIUS_M


def in_bounds(lon: float, lat: float, bounds: list[float]) -> bool:
    west, east, south, north = bounds
    return west <= lon <= east and south <= lat <= north


def read_edges(path: Path, bounds: list[float]) -> tuple[list[tuple], dict]:
    """Stream every sheet. The source position is *latitude* / longitude."""
    points = set()
    stats = Counter(valid=0, missing=0, invalid=0, outside=0)
    sheets = {}
    days = set()
    time_ranges = {}
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in book.worksheets:
            rows = sheet.iter_rows(values_only=True)
            header = [str(v).strip().lower() for v in next(rows, ())]
            # The original header misspells longitude and sheet 2 has empty columns.
            header = [v.replace("lontitude", "longitude") for v in header]
            try:
                pos = header.index("location(latitude/longitude)")
                month, day = header.index("month"), header.index("date")
                time_columns = [(key, header.index(key)) for key in ("start time", "end time")]
            except ValueError as exc:
                raise ValueError(f"{sheet.title}: unexpected telecom header {header}") from exc
            count = 0
            for row in rows:
                count += 1
                if row[month] and row[day]:
                    days.add(f"{int(row[month]):06d}{int(row[day]):02d}")
                for key, column in time_columns:
                    value = row[column]
                    if isinstance(value, datetime):
                        lo, hi = time_ranges.get(key, (value, value))
                        time_ranges[key] = (min(lo, value), max(hi, value))
                value = row[pos]
                if value is None or not str(value).strip():
                    stats["missing"] += 1
                    continue
                try:
                    lat, lon = map(float, str(value).split("/"))
                except ValueError:
                    stats["invalid"] += 1
                    continue
                if not in_bounds(lon, lat, bounds):
                    stats["outside"] += 1
                    continue
                points.add((lon, lat))
                stats["valid"] += 1
            sheets[sheet.title] = count
    finally:
        book.close()

    edges = [(f"e{i:04d}", lon, lat) for i, (lon, lat) in enumerate(sorted(points), 1)]
    return edges, dict(
        stats, rows=sum(sheets.values()), sheets=sheets, unique=len(edges),
        reporting_dates=sorted(days),
        actual_times={key: [lo.isoformat(" "), hi.isoformat(" ")]
                      for key, (lo, hi) in time_ranges.items()},
    )


def read_vehicles(
    directory: Path, bounds: list[float], center: datetime, minutes: int,
) -> tuple[list[tuple], dict]:
    """Keep the closest valid observation per ID, breaking ties by earlier time."""
    if minutes < 0:
        raise ValueError("window minutes must be non-negative")
    window = timedelta(minutes=minutes)
    start, end = center - window, center + window
    best = {}
    stats = Counter(files=0, rows=0, invalid=0, outside=0, in_window=0)
    for path in sorted(directory.glob("Taxi_*")):
        if not path.is_file() or not path.name.removeprefix("Taxi_").isdigit():
            continue
        stats["files"] += 1
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.reader(stream):
                stats["rows"] += 1
                if len(row) != 7 or not row[0].strip():
                    stats["invalid"] += 1
                    continue
                try:
                    time = datetime.fromisoformat(row[1].strip())
                    lon, lat = float(row[2]), float(row[3])
                except ValueError:
                    stats["invalid"] += 1
                    continue
                if time.tzinfo is not None:
                    stats["invalid"] += 1
                    continue
                if not in_bounds(lon, lat, bounds):
                    stats["outside"] += 1
                    continue
                if not start <= time <= end:
                    continue
                stats["in_window"] += 1
                vid = row[0].strip()
                key = (abs(time - center), time)
                if vid not in best or key < best[vid][0]:
                    best[vid] = (key, lon, lat)
    if not stats["files"]:
        raise FileNotFoundError(f"No Taxi_<id> files found in {directory}")
    vehicles = [(vid, lon, lat, time.isoformat(" "))
                for vid, ((_, time), lon, lat) in sorted(best.items())]
    return vehicles, dict(stats, unique=len(vehicles))


def project(lon: float, lat: float, center_lon: float, center_lat: float) -> tuple[float, float]:
    """Local equirectangular coordinates in metres, east and north positive."""
    x = (lon - center_lon) * M_PER_DEG * math.cos(math.radians(center_lat))
    y = (lat - center_lat) * M_PER_DEG
    return x, y


def candidate_boxes(points: list[tuple], origin: list[float], size: int, step: int) -> dict:
    """Index all grid-centred squares containing each point, without scanning empty space."""
    half = size / 2
    boxes = defaultdict(list)

    def cells(distance):
        return range(math.ceil((distance - half) / step), math.floor((distance + half) / step) + 1)

    for pid, lon, lat, *_ in points:
        y = (lat - origin[1]) * M_PER_DEG
        for j in cells(y):
            # Use this row's centre latitude for both selection and projection.
            center_lat = origin[1] + j * step / M_PER_DEG
            x, _ = project(lon, lat, origin[0], center_lat)
            for i in cells(x):
                boxes[i, j].append((pid, x - i * step + half, y - j * step + half))
    return boxes


def sample_scenarios(
    edges: list[tuple], vehicles: list[tuple], area: dict,
    seed: int, origin: list[float], step: int,
) -> list[dict]:
    """Select the most demanding window first. Prefer minimal within-group overlap."""
    size, n = area["size_m"], area["n_edges"]
    count = area["repeats"]
    if step <= 0 or size <= 0 or n < 1 or count < 1:
        raise ValueError("grid step, area size, edges and scenario count must be positive")
    rng = np.random.default_rng([seed, size])
    edge_boxes = candidate_boxes(edges, origin, size, step)
    taxi_boxes = candidate_boxes(vehicles, origin, size, step)
    used = []
    scenes = []

    def overlap(cell):
        x, y = cell
        return sum(max(0, size - abs(x - i) * step) * max(0, size - abs(y - j) * step)
                   for i, j in used)

    def sample(rows, k):
        chosen = [rows[i] for i in rng.choice(len(rows), k, replace=False)]
        return [r[0] for r in chosen], [[r[1], r[2]] for r in chosen]

    for index in reversed(range(count)):
        m = area["m_vehicles"] + index - count // 2
        eligible = [cell for cell, points in edge_boxes.items()
                    if len(points) >= n and len(taxi_boxes.get(cell, ())) >= m and cell not in used]
        if not eligible or m < 1:
            raise ValueError(f"No distinct {size} m box for N={n}, M={m}. "
                             "Check the time window, grid step and data coverage.")
        rng.shuffle(eligible)
        cell = min(eligible, key=overlap)
        used.append(cell)
        i, j = cell
        lat = origin[1] + j * step / M_PER_DEG
        lon = origin[0] + i * step / (M_PER_DEG * math.cos(math.radians(lat)))
        edge_ids, edge_pos = sample(edge_boxes[cell], n)
        vehicle_ids, vehicle_pos = sample(taxi_boxes[cell], m)
        scenes.append({
            "scenario_id": f"{size}-{index + 1:02d}", "area_m": size,
            "n_edges": n, "m_vehicles": m, "center_lon_lat": [lon, lat],
            "seed": int(rng.integers(2**32)),
            "edges": edge_ids, "edge_pos": edge_pos,
            "vehicles": vehicle_ids, "vehicle_pos": vehicle_pos,
        })
    return scenes[::-1]


def write_processed(directory: Path, edges: list[tuple], vehicles: list[tuple], manifest: dict) -> None:
    """Finish all three files before replacing any previous outputs."""
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        for filename, header, rows in (
            ("edges.csv", ["edge_id", "lon", "lat"], edges),
            ("vehicles.csv", ["vehicle_id", "lon", "lat", "time"], vehicles),
        ):
            with (stage / filename).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(rows)
        (stage / "scenarios.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        for filename in ("edges.csv", "vehicles.csv", "scenarios.json"):
            (stage / filename).replace(directory / filename)


def main(argv: list[str] | None = None) -> None:
    config = load_config()
    data, spec = config["data"], config["scenarios"]
    areas = {a["size_m"]: a for a in spec["areas"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telecom", type=Path, default=TELECOM)
    parser.add_argument("--taxi-dir", type=Path, default=TAXI)
    parser.add_argument("--output-dir", type=Path, default=ROOT / data["processed_dir"])
    parser.add_argument("--time", default=data["time"], help="local YYYY-MM-DD HH:MM:SS")
    parser.add_argument("--window-minutes", type=int, default=data["window_minutes"],
                        help="minutes on each side, inclusive")
    parser.add_argument("--areas", nargs="+", type=int, choices=areas, default=list(areas))
    parser.add_argument("--scenarios-per-area", type=int)
    parser.add_argument("--grid-step-m", type=int, default=data["grid_step_m"])
    parser.add_argument("--seed", type=int, default=spec["seed"])
    parser.add_argument("--dry-run", action="store_true", help="check feasibility without writing")
    args = parser.parse_args(argv)
    try:
        center = datetime.strptime(args.time, "%Y-%m-%d %H:%M:%S")
    except ValueError as exc:
        parser.error(str(exc))
    if args.window_minutes < 0 or args.seed < 0 or args.grid_step_m <= 0:
        parser.error("window and seed must be non-negative, grid step must be positive")
    if len(set(args.areas)) != len(args.areas):
        parser.error("duplicate area sizes")
    if args.scenarios_per_area is not None and not 1 <= args.scenarios_per_area <= 5:
        parser.error("choose 1 to 5 scenarios per area")

    bounds = data["bounds"]
    west, east, south, north = bounds
    origin = [(west + east) / 2, (south + north) / 2]
    print(f"Reading {args.telecom}", flush=True)
    edges, edge_stats = read_edges(args.telecom, bounds)
    print("Telecom:", edge_stats, flush=True)
    vehicles, vehicle_stats = read_vehicles(args.taxi_dir, bounds, center, args.window_minutes)
    print("Taxi:", vehicle_stats, flush=True)
    scenes = []
    for size in args.areas:
        area = areas[size].copy()
        if args.scenarios_per_area is not None:
            area["repeats"] = args.scenarios_per_area
        scenes.extend(sample_scenarios(edges, vehicles, area, args.seed, origin, args.grid_step_m))
    with args.telecom.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    manifest = {
        "version": 1, "source": "shanghai_telecom_taxi", "seed": args.seed,
        "time_window": {"center": center.isoformat(" "), "minutes_each_side": args.window_minutes},
        "bounds_lon_lat": bounds, "grid_origin_lon_lat": origin, "grid_step_m": args.grid_step_m,
        "projection": "local_equirectangular", "earth_radius_m": EARTH_RADIUS_M,
        "selection": {
            "vehicle_position": "nearest valid observation, earlier timestamp breaks ties",
            "regions": "descending vehicle count, minimum within-area overlap",
            "points": "uniform sampling without replacement inside each region",
            "vehicle_counts": "area.m_vehicles + index - repeats // 2 (zero-based index)",
        },
        "inputs": {"telecom_xlsx": args.telecom.as_posix(),
                   "telecom_sha256": digest.hexdigest(), "taxi_dir": args.taxi_dir.as_posix()},
        "telecom": edge_stats, "taxi": vehicle_stats, "scenarios": scenes,
    }
    for sc in scenes:
        print(f"{sc['scenario_id']}: N={sc['n_edges']}, M={sc['m_vehicles']}")
    if not args.dry_run:
        write_processed(args.output_dir, edges, vehicles, manifest)
        print(f"Wrote {len(scenes)} scenarios to {args.output_dir}")


if __name__ == "__main__":
    main()
