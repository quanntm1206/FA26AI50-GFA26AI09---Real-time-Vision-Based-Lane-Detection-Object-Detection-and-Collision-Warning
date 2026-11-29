"""Map-oracle-conditioned paint-component availability on Town04 development.

Association here uses OpenDRIVE-projected curves. It is an upper-bound
diagnostic, never a deployable RGB-only predictor or legal/physical ground truth.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics

import cv2
import numpy as np
from PIL import Image

from scripts.compare_quan_carla_paint_map import nearest_mask_pixel
from scripts.validate_quan_carla_roadline_dynamic import sha, validate_capture


def _distance_to_polyline(pixels_xy: np.ndarray, polyline_xy: list[tuple[float, float]]
                          ) -> float:
    if not polyline_xy:
        return float("inf")
    points = np.asarray(polyline_xy, dtype=float)
    if len(points) == 1:
        return float(np.sqrt(np.min(np.sum((pixels_xy - points[0]) ** 2, axis=1))))
    best = float("inf")
    for a, b in zip(points[:-1], points[1:]):
        direction = b - a
        length_sq = float(direction @ direction)
        if length_sq == 0:
            distances_sq = np.sum((pixels_xy - a) ** 2, axis=1)
        else:
            t = np.clip(((pixels_xy - a) @ direction) / length_sq, 0.0, 1.0)
            projected = a + t[:, None] * direction
            distances_sq = np.sum((pixels_xy - projected) ** 2, axis=1)
        best = min(best, float(np.min(distances_sq)))
    return float(np.sqrt(best))


def assign_components(mask: np.ndarray,
                      left_curve: list[tuple[float, float]],
                      right_curve: list[tuple[float, float]],
                      *, max_distance_px: float, margin_px: float) -> dict:
    if (mask.ndim != 2 or max_distance_px <= 0 or margin_px < 0
            or not np.isfinite(max_distance_px + margin_px)):
        raise ValueError("invalid component-association input")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    assigned = {"left": np.zeros_like(mask, dtype=bool),
                "right": np.zeros_like(mask, dtype=bool),
                "unknown": np.zeros_like(mask, dtype=bool)}
    component_count = {"left": 0, "right": 0, "unknown": 0}
    for component_id in range(1, count):
        if stats[component_id, cv2.CC_STAT_AREA] <= 0:
            continue
        x, y, width, height, _ = stats[component_id]
        local_y, local_x = np.nonzero(labels[y:y + height, x:x + width] == component_id)
        ys, xs = local_y + y, local_x + x
        pixels = np.column_stack((xs, ys)).astype(float)
        d_left = _distance_to_polyline(pixels, left_curve)
        d_right = _distance_to_polyline(pixels, right_curve)
        side = "unknown"
        if d_left <= max_distance_px and d_left + margin_px < d_right:
            side = "left"
        elif d_right <= max_distance_px and d_right + margin_px < d_left:
            side = "right"
        assigned[side][ys, xs] = True
        component_count[side] += 1
    return {
        "left_mask": assigned["left"], "right_mask": assigned["right"],
        "unknown_mask": assigned["unknown"],
        "left_pixels": int(assigned["left"].sum()),
        "right_pixels": int(assigned["right"].sum()),
        "unknown_pixels": int(assigned["unknown"].sum()),
        "component_count": component_count,
    }


def nearest_side_pixel(side_mask: np.ndarray, u: float, v: float
                       ) -> tuple[float, int, int] | None:
    return nearest_mask_pixel(side_mask, u, v)


def analyze(map_summary_path: Path, map_records_path: Path, capture_report_path: Path,
            output_dir: Path, *, max_distance_px: float = 20.0,
            margin_px: float = 3.0) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    source = json.loads(map_summary_path.read_text(encoding="utf-8"))
    if (source.get("schema") != "quan-carla-map-paint-alignment-v1"
            or source.get("status") != "SIMULATOR_DIAGNOSTIC_ONLY"
            or source.get("map") != "Carla/Maps/Town04_Opt"
            or source.get("records_sha256") != sha(map_records_path)
            or source.get("capture_report_sha256") != sha(capture_report_path)):
        raise RuntimeError("map-paint source binding/scope mismatch")
    validated = validate_capture(capture_report_path)
    if validated["status"] != "READY_FOR_SIMULATOR_DIAGNOSTIC":
        raise RuntimeError("capture validator rejected source")
    capture = json.loads(capture_report_path.read_text(encoding="utf-8"))
    raw_records = [json.loads(line) for line in map_records_path.read_text(
        encoding="utf-8").splitlines() if line.strip()]
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in raw_records:
        grouped[(record["sample_id"], record["side"])].append(record)
    expected_per_side = len(source["sample_distances_m"])
    if (len(raw_records) != len(capture["rows"]) * expected_per_side * 2
            or any(len(grouped[(row["sample_id"], side)]) != expected_per_side
                   for row in capture["rows"] for side in ("left", "right"))):
        raise RuntimeError("map-paint record coverage mismatch")
    output_dir.mkdir(parents=True)
    output_rows = []
    frame_stats = []
    for row in capture["rows"]:
        sample = row["sample_id"]
        curves = {}
        for side in ("left", "right"):
            ordered = sorted(grouped[(sample, side)], key=lambda item: item["map_forward_distance_m"])
            curves[side] = [tuple(record["projected_pixel"]) for record in ordered
                            if record["projected_pixel"] is not None]
        mask_path = capture_report_path.parent / (sample + "_roadline_mask.png")
        with Image.open(mask_path) as image:
            mask = np.asarray(image) == 255
        result = assign_components(mask, curves["left"], curves["right"],
                                   max_distance_px=max_distance_px, margin_px=margin_px)
        if (result["left_pixels"] + result["right_pixels"] + result["unknown_pixels"]
                != int(mask.sum())):
            raise RuntimeError(f"component accounting mismatch: {sample}")
        frame_stats.append({"sample_id": sample, "frame_index": row["frame_index"],
                            "left_pixels": result["left_pixels"],
                            "right_pixels": result["right_pixels"],
                            "unknown_pixels": result["unknown_pixels"],
                            "component_count": result["component_count"]})
        for side in ("left", "right"):
            side_mask = result[side + "_mask"]
            for record in grouped[(sample, side)]:
                projected = record["projected_pixel"]
                nearest = nearest_side_pixel(side_mask, *projected) if projected else None
                output_rows.append({
                    "sample_id": sample, "frame_index": row["frame_index"],
                    "side": side,
                    "map_forward_distance_m": record["map_forward_distance_m"],
                    "projected_pixel": projected,
                    "nearest_any_paint_distance_px": record["nearest_any_paint_distance_px"],
                    "nearest_assigned_side_paint_distance_px": nearest[0] if nearest else None,
                    "nearest_assigned_side_paint_pixel": [nearest[1], nearest[2]] if nearest else None,
                    "reason_code": ("MAP_POINT_OUTSIDE_IMAGE" if projected is None else
                                    "NO_SIDE_ASSIGNED_PAINT" if nearest is None else None),
                })
    record_path = output_dir / "side_association_records.jsonl"
    with record_path.open("x", encoding="utf-8") as stream:
        for row in output_rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    side_summary = {}
    for side in ("left", "right"):
        side_rows = [row for row in output_rows if row["side"] == side]
        in_image = [row for row in side_rows if row["projected_pixel"] is not None]
        distances = [row["nearest_assigned_side_paint_distance_px"] for row in in_image
                     if row["nearest_assigned_side_paint_distance_px"] is not None]
        side_summary[side] = {
            "expected_map_samples": len(side_rows),
            "projected_in_image": len(in_image),
            "samples_with_assigned_paint": len(distances),
            "assigned_paint_frames": sum(stat[side + "_pixels"] > 0 for stat in frame_stats),
            "assigned_pixels_total": sum(stat[side + "_pixels"] for stat in frame_stats),
            "distance_px_median_conditional": statistics.median(distances) if distances else None,
            "distance_px_p95_conditional": float(np.percentile(distances, 95)) if distances else None,
            "distance_px_le_5_rate_conditional": sum(d <= 5 for d in distances) / len(distances)
            if distances else None,
        }
    summary = {
        "schema": "quan-carla-oracle-conditioned-paint-components-v1",
        "status": "DEVELOPMENT_DIAGNOSTIC_ONLY",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_scope": "map-conditioned CARLA paint components; NOT a deployable predictor",
        "map_summary_path": str(map_summary_path), "map_summary_sha256": sha(map_summary_path),
        "map_records_path": str(map_records_path), "map_records_sha256": sha(map_records_path),
        "capture_report_path": str(capture_report_path),
        "capture_report_sha256": sha(capture_report_path),
        "parameters": {"max_component_to_map_distance_px": max_distance_px,
                       "side_margin_px": margin_px,
                       "status": "exploratory_Town04_development_only"},
        "frame_count": len(frame_stats),
        "frame_stats": frame_stats,
        "side_summary": side_summary,
        "unknown_pixels_total": sum(stat["unknown_pixels"] for stat in frame_stats),
        "records_path": str(record_path), "records_sha256": sha(record_path),
        "physical_ground_truth": False, "independent_road_ground_truth": False,
        "warning_enabled": False,
    }
    (output_dir / "summary.json").write_text(json.dumps(
        summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-summary", type=Path, required=True)
    parser.add_argument("--map-records", type=Path, required=True)
    parser.add_argument("--capture-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-distance-px", type=float, default=20.0)
    parser.add_argument("--margin-px", type=float, default=3.0)
    args = parser.parse_args()
    summary = analyze(args.map_summary, args.map_records, args.capture_report,
                      args.output_dir, max_distance_px=args.max_distance_px,
                      margin_px=args.margin_px)
    print(json.dumps({"status": summary["status"], "frame_count": summary["frame_count"],
                      "side_summary": summary["side_summary"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
