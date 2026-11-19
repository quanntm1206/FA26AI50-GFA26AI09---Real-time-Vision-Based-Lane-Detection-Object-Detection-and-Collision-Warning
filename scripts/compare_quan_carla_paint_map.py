"""Read-only Town04 map-boundary versus rendered RoadLine pixel diagnostic.

Nearest *any* RoadLine pixel is a lower-bound alignment check, not proof of
marking identity, metric lane-intrusion accuracy, or independent road GT.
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
from PIL import Image

from scripts.capture_quan_carla_metric import boundary_world_points
from scripts.evaluate_quan_carla_metric import project_world_to_pixel
from scripts.validate_quan_carla_roadline_dynamic import sha, validate_capture


SAMPLE_DISTANCES_M = (0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 20.0)


def camera_intrinsics(width: int, height: int, horizontal_fov_deg: float
                      ) -> tuple[float, float, float, float]:
    if width <= 0 or height <= 0 or not 0 < horizontal_fov_deg < 180:
        raise ValueError("invalid camera intrinsics")
    focal = width / (2 * math.tan(math.radians(horizontal_fov_deg) / 2))
    return focal, focal, width / 2, height / 2


def nearest_mask_pixel(mask: np.ndarray, u: float, v: float
                       ) -> tuple[float, int, int] | None:
    if mask.ndim != 2 or not math.isfinite(u) or not math.isfinite(v):
        raise ValueError("invalid mask/pixel")
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    distances_sq = (xs.astype(float) - u) ** 2 + (ys.astype(float) - v) ** 2
    choice = int(np.argmin(distances_sq))
    return float(math.sqrt(float(distances_sq[choice]))), int(xs[choice]), int(ys[choice])


def evaluate(capture_report_path: Path, validation_manifest_path: Path,
             output_dir: Path, *, host: str, port: int) -> dict:
    import carla

    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    validation = json.loads(validation_manifest_path.read_text(encoding="utf-8"))
    if (validation.get("status") != "READY_FOR_SIMULATOR_DIAGNOSTIC"
            or validation.get("source_report_sha256") != sha(capture_report_path)
            or validation.get("physical_ground_truth") is not False):
        raise RuntimeError("source validation binding/scope mismatch")
    fresh_validation = validate_capture(capture_report_path)
    if fresh_validation["source_report_sha256"] != validation["source_report_sha256"]:
        raise RuntimeError("capture report changed after validation")
    capture = json.loads(capture_report_path.read_text(encoding="utf-8"))
    camera = capture["camera"]
    width, height = camera["width"], camera["height"]
    fx, fy, cx, cy = camera_intrinsics(width, height, camera["fov_deg"])
    client = carla.Client(host, port)
    client.set_timeout(30)
    if client.get_server_version() != "0.9.16":
        raise RuntimeError("CARLA version mismatch")
    road_map = client.get_world().get_map()
    if road_map.name != "Carla/Maps/Town04_Opt":
        raise RuntimeError("development map mismatch")
    output_dir.mkdir(parents=True)
    record_path = output_dir / "map_paint_alignment.jsonl"
    side_distances: dict[str, list[float]] = defaultdict(list)
    side_projected = defaultdict(int)
    side_expected = defaultdict(int)
    frames_with_paint = 0
    with record_path.open("x", encoding="utf-8") as stream:
        for row in capture["rows"]:
            sample = row["sample_id"]
            mask_path = capture_report_path.parent / (sample + "_roadline_mask.png")
            with Image.open(mask_path) as image:
                mask = np.asarray(image) == 255
            frames_with_paint += int(bool(mask.any()))
            reference = road_map.get_waypoint_xodr(5, -1, row["reference_s_m"])
            if reference is None:
                raise RuntimeError(f"map reference unavailable: {sample}")
            for side in ("left", "right"):
                points = boundary_world_points(carla, road_map, reference, side,
                                               distances=SAMPLE_DISTANCES_M)
                if len(points) != len(SAMPLE_DISTANCES_M):
                    raise RuntimeError(f"incomplete map sampling: {sample}/{side}")
                side_expected[side] += len(SAMPLE_DISTANCES_M)
                for distance_m, point in zip(SAMPLE_DISTANCES_M, points):
                    xyz = [point.x, point.y, point.z]
                    pixel = project_world_to_pixel(xyz, row["camera_inverse_matrix"],
                                                   fx, fy, cx, cy)
                    result = {"sample_id": sample, "frame_index": row["frame_index"],
                              "side": side, "map_forward_distance_m": distance_m,
                              "map_world_point_m": xyz, "projected_pixel": None,
                              "nearest_any_paint_pixel": None,
                              "nearest_any_paint_distance_px": None,
                              "reason_code": None}
                    if pixel is None or not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
                        result["reason_code"] = "MAP_POINT_OUTSIDE_IMAGE"
                    else:
                        side_projected[side] += 1
                        result["projected_pixel"] = list(pixel)
                        nearest = nearest_mask_pixel(mask, *pixel)
                        if nearest is None:
                            result["reason_code"] = "ROADLINE_MASK_EMPTY"
                        else:
                            result["nearest_any_paint_distance_px"] = nearest[0]
                            result["nearest_any_paint_pixel"] = [nearest[1], nearest[2]]
                            side_distances[side].append(nearest[0])
                    stream.write(json.dumps(result, allow_nan=False) + "\n")
    sides = {}
    for side in ("left", "right"):
        values = side_distances[side]
        sides[side] = {
            "map_samples_expected": side_expected[side],
            "map_samples_projected_in_image": side_projected[side],
            "map_samples_with_any_paint": len(values),
            "coverage_projected_over_expected": side_projected[side] / side_expected[side],
            "nearest_any_paint_px_median": statistics.median(values) if values else None,
            "nearest_any_paint_px_p95": float(np.percentile(values, 95)) if values else None,
            "nearest_any_paint_px_le_5_rate": sum(v <= 5 for v in values) / len(values) if values else None,
        }
    summary = {
        "schema": "quan-carla-map-paint-alignment-v1",
        "status": "SIMULATOR_DIAGNOSTIC_ONLY",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_scope": "OpenDRIVE corridor projection versus semantic RoadLine pixels on Town04 dev",
        "metric_interpretation": "nearest ANY paint gives optimistic pixel lower bound; no line identity or metric GT",
        "capture_report_path": str(capture_report_path),
        "capture_report_sha256": sha(capture_report_path),
        "validation_manifest_path": str(validation_manifest_path),
        "validation_manifest_sha256": sha(validation_manifest_path),
        "carla_version": client.get_server_version(), "map": road_map.name,
        "sample_distances_m": SAMPLE_DISTANCES_M,
        "frame_count": len(capture["rows"]), "frames_with_roadline": frames_with_paint,
        "sides": sides,
        "records_path": str(record_path), "records_sha256": sha(record_path),
        "physical_ground_truth": False, "independent_road_ground_truth": False,
        "warning_enabled": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-report", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2003)
    args = parser.parse_args()
    summary = evaluate(args.capture_report, args.validation_manifest, args.output_dir,
                       host=args.host, port=args.port)
    print(json.dumps({"status": summary["status"], "frame_count": summary["frame_count"],
                      "sides": summary["sides"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
