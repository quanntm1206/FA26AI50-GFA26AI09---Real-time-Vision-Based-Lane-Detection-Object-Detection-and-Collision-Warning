"""Conditional CARLA depth-encoding control on map/paint-coincident dev pixels.

This tests a simulator coordinate interpretation, not depth accuracy on roads.
The <=1 px selection is conditional/post-hoc Town04 development evidence only.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics

import numpy as np

from scripts.validate_quan_carla_roadline_dynamic import sha, validate_capture


MAX_ALIGNMENT_PX = 1.0


def camera_coordinates(world_xyz: list[float], inverse_matrix) -> tuple[float, float, float]:
    inverse = np.asarray(inverse_matrix, dtype=float)
    if inverse.shape != (4, 4) or not np.isfinite(inverse).all():
        raise ValueError("invalid camera inverse matrix")
    world = np.asarray(world_xyz, dtype=float)
    if world.shape != (3,) or not np.isfinite(world).all():
        raise ValueError("invalid world point")
    camera = inverse @ np.array([*world, 1.0])
    return float(camera[0]), float(camera[1]), float(camera[2])


def depth_residuals(measured_depth_m: float,
                    camera_xyz: tuple[float, float, float]) -> dict[str, float]:
    if (not math.isfinite(measured_depth_m) or not 0 < measured_depth_m < 1000
            or not all(math.isfinite(x) for x in camera_xyz)
            or camera_xyz[0] <= 0):
        raise ValueError("invalid depth/camera point")
    return {
        "abs_forward_residual_m": abs(measured_depth_m - camera_xyz[0]),
        "abs_euclidean_residual_m": abs(measured_depth_m - math.dist((0, 0, 0), camera_xyz)),
    }


def evaluate(map_summary_path: Path, map_records_path: Path,
             capture_report_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    source = json.loads(map_summary_path.read_text(encoding="utf-8"))
    if (source.get("schema") != "quan-carla-map-paint-alignment-v1"
            or source.get("status") != "SIMULATOR_DIAGNOSTIC_ONLY"
            or source.get("map") != "Carla/Maps/Town04_Opt"
            or source.get("records_sha256") != sha(map_records_path)
            or source.get("capture_report_sha256") != sha(capture_report_path)):
        raise RuntimeError("source map/records/capture binding mismatch")
    validation = validate_capture(capture_report_path)
    capture = json.loads(capture_report_path.read_text(encoding="utf-8"))
    capture_rows = {row["sample_id"]: row for row in capture["rows"]}
    raw = [json.loads(line) for line in map_records_path.read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if len(raw) != len(capture_rows) * 2 * len(source["sample_distances_m"]):
        raise RuntimeError("map record coverage mismatch")
    selected = [row for row in raw if row["nearest_any_paint_distance_px"] is not None
                and row["nearest_any_paint_distance_px"] <= MAX_ALIGNMENT_PX]
    depth_cache = {}
    records = []
    for row in selected:
        sample = row["sample_id"]
        if sample not in capture_rows:
            raise RuntimeError("map sample not in validated capture")
        if sample not in depth_cache:
            path = capture_report_path.parent / (sample + "_depth.npz")
            with np.load(path, allow_pickle=False) as bundle:
                depth_cache[sample] = bundle["depth_m"]
        x, y = row["nearest_any_paint_pixel"]
        depth = float(depth_cache[sample][y, x])
        camera_xyz = camera_coordinates(row["map_world_point_m"],
                                        capture_rows[sample]["camera_inverse_matrix"])
        residual = depth_residuals(depth, camera_xyz)
        records.append({
            "sample_id": sample, "side": row["side"],
            "map_forward_distance_m": row["map_forward_distance_m"],
            "map_paint_alignment_px": row["nearest_any_paint_distance_px"],
            "paint_pixel": [x, y],
            "sensor_depth_m": depth, "map_camera_forward_m": camera_xyz[0],
            "map_camera_euclidean_m": math.dist((0, 0, 0), camera_xyz),
            **residual,
        })
    output_dir.mkdir(parents=True)
    record_path = output_dir / "depth_control_records.jsonl"
    with record_path.open("x", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    groups = defaultdict(list)
    for row in records:
        groups[row["side"]].append(row)
    sides = {}
    for side in ("left", "right"):
        values = groups[side]
        forward = [row["abs_forward_residual_m"] for row in values]
        euclidean = [row["abs_euclidean_residual_m"] for row in values]
        in_image = source["sides"][side]["map_samples_projected_in_image"]
        sides[side] = {
            "aligned_samples": len(values),
            "aligned_over_in_image": len(values) / in_image,
            "forward_abs_residual_m_median": statistics.median(forward) if forward else None,
            "forward_abs_residual_m_p95": float(np.percentile(forward, 95)) if forward else None,
            "euclidean_abs_residual_m_median": statistics.median(euclidean) if euclidean else None,
        }
    result = {
        "schema": "quan-carla-depth-encoding-control-v1",
        "status": "CONDITIONAL_SIMULATOR_GEOMETRY_CONTROL_ONLY",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_scope": "Town04 aligned map/paint pixels; not physical depth or lateral MAE",
        "selection": {"max_nearest_any_paint_distance_px": MAX_ALIGNMENT_PX,
                      "status": "posthoc_development_control_only"},
        "source_map_summary_path": str(map_summary_path),
        "source_map_summary_sha256": sha(map_summary_path),
        "source_map_records_sha256": sha(map_records_path),
        "source_capture_report_sha256": validation["source_report_sha256"],
        "selected_record_count": len(records), "sides": sides,
        "records_path": str(record_path), "records_sha256": sha(record_path),
        "physical_ground_truth": False, "metric_intrusion_gate_evaluated": False,
        "warning_enabled": False,
    }
    (output_dir / "summary.json").write_text(json.dumps(
        result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-summary", type=Path, required=True)
    parser.add_argument("--map-records", type=Path, required=True)
    parser.add_argument("--capture-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.map_summary, args.map_records, args.capture_report, args.output_dir)
    print(json.dumps({"status": result["status"], "selected": result["selected_record_count"],
                      "sides": result["sides"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
