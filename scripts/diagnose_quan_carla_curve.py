"""Compare Phase B line/IPM oracle with curve-aware OpenDRIVE geometry on development frames only."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from adas_baselines.lane.curve_geometry import CurveGeometryError, crossing_at_five_cm, footprint_clearance_to_boundary
from adas_baselines.lane.intrusion import CameraProfile
from scripts.evaluate_quan_carla_metric import ground_from_pixels, project_world_to_pixel, sha256


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _percentile(values: list[float], fraction: float) -> float | None:
    return sorted(values)[math.ceil(fraction * len(values)) - 1] if values else None


def metric(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    errors = []
    tp = fp = fn = 0
    signed_by_side = defaultdict(list)
    directions = []
    for row in rows:
        truth = row["ground_truth_intrusion_m"]
        pred = row[mode + "_intrusion_m"]
        if truth is None:
            continue
        if pred is None:
            if crossing_at_five_cm(truth):
                fn += 1
            continue
        error = pred - truth
        errors.append(error)
        signed_by_side[row["side"]].append(error)
        t_cross = crossing_at_five_cm(truth)
        p_cross = crossing_at_five_cm(pred)
        tp += t_cross and p_cross
        fp += not t_cross and p_cross
        fn += t_cross and not p_cross
        if row["actual_center_offset_m"] is not None and abs(row["actual_center_offset_m"]) >= 0.05 and row[mode + "_correction_direction"] is not None:
            directions.append(row[mode + "_correction_direction"] == row["ground_truth_correction_direction"])
    absolute = [abs(x) for x in errors]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    return {
        "samples": len(rows), "valid": len(errors), "unknown_rate": (len(rows)-len(errors))/len(rows),
        "mae_m": statistics.mean(absolute) if absolute else None,
        "p95_abs_m": _percentile(absolute, 0.95),
        "crossing_tp": tp, "crossing_fp": fp, "crossing_fn": fn, "crossing_f1": f1,
        "correction_direction_accuracy": statistics.mean(directions) if directions else None,
        "mean_signed_bias_by_side_m": {side: statistics.mean(values) for side, values in signed_by_side.items()},
    }


def _boundary(record: dict[str, Any], side: str, *, dense: bool) -> list[tuple[float, float]]:
    name = ("dense_" if dense else "") + side + "_boundary_vehicle_points_m"
    return [(float(p[0]), -float(p[1])) for p in record[name]]


def _clearance(points: list[tuple[float, float]], footprint: list[tuple[float, float]], side: str) -> float | None:
    try:
        return footprint_clearance_to_boundary(points, footprint, side=side)
    except CurveGeometryError:
        return None


def _phase_b_oracle(record: dict[str, Any], side: str, profile: CameraProfile,
                    footprint: list[tuple[float, float]]) -> tuple[float | None, int, float | None]:
    inverse = record["camera_inverse_matrix"]
    pixels = [pixel for point in record[side + "_boundary_world_points_m"] if
              (pixel := project_world_to_pixel(point, inverse, profile.fx, profile.fy, profile.cx, profile.cy)) is not None]
    ground = ground_from_pixels(pixels, profile, in_image_only=False, max_x_m=30.0)
    if not ground:
        return None, 0, None
    # Exactly the Phase B near-footprint median/linear-fit approximation: x<0
    # points are excluded by ground_from_pixels and the remaining line is
    # extrapolated to the rear footprint corners.
    ordered = sorted((p[0], p[1]) for p in ground)
    if len(ordered) < 2:
        return None, len(ordered), None
    def y_at(x: float) -> float:
        if x <= ordered[0][0]:
            a, b = ordered[:2]
        elif x >= ordered[-1][0]:
            a, b = ordered[-2:]
        else:
            a, b = next((a, b) for a, b in zip(ordered, ordered[1:]) if a[0] <= x <= b[0])
        return a[1] + (x-a[0]) * (b[1]-a[1])/(b[0]-a[0])
    clearance = min((y_at(x)-y if side == "left" else y-y_at(x)) for x,y in footprint)
    return clearance, len(ground), y_at(0.0)


def _actual_center_offset(left: list[tuple[float, float]], right: list[tuple[float, float]]) -> tuple[float | None, float | None]:
    """Signed ego offset and heading from map centerline nearest actual actor origin."""
    if len(left) < 2 or len(left) != len(right):
        return None, None
    center = [((a[0]+b[0])/2, (a[1]+b[1])/2) for a,b in zip(left,right)]
    choices = []
    for a,b in zip(center,center[1:]):
        dx,dy=b[0]-a[0],b[1]-a[1]
        length_sq=dx*dx+dy*dy
        if length_sq <= 1e-12:
            continue
        t=max(0.0,min(1.0,(-a[0]*dx-a[1]*dy)/length_sq))
        x,y=a[0]+t*dx,a[1]+t*dy
        choices.append((x*x+y*y,(dx*(-y)-dy*(-x))/math.sqrt(length_sq),math.degrees(math.atan2(dy,dx))))
    if not choices:
        return None,None
    _,offset,heading=min(choices,key=lambda x:x[0])
    return offset,-heading


def diagnose(run_root: Path, *, oracle_sampling_stride: int | None = None,
             output_label: str = "oracle_diagnostic") -> dict[str, Any]:
    manifest = load(run_root / "manifest.json")
    scenario = load(run_root / "manifests/scenarios.json")
    if manifest.get("split_role") != "development" or scenario.get("split_role") != "development":
        raise RuntimeError("diagnostics may only read a frozen development split")
    if sha256(run_root / "manifests/scenarios.json") != manifest["scenario_manifest_sha256"]:
        raise RuntimeError("development scenario manifest hash changed")
    camera = load(run_root / "config/camera.json")
    profile = CameraProfile("carla-phase-c", camera["image_width"], camera["image_height"], camera["fx_px"],
                            camera["fy_px"], camera["cx_px"], camera["cy_px"], tuple(camera["distortion"]),
                            camera["mount_z_m"], -camera["mount_pitch_deg_carla"], camera["mount_yaw_deg"],
                            camera["mount_roll_deg"], camera["mount_x_m"], "carla_frozen", 0.0)
    files = sorted((run_root / "ground_truth/records").glob("*.json"))
    if len(files) != scenario["sample_count_expected"]:
        raise RuntimeError("development capture coverage mismatch")
    diagnostic = []
    for path in files:
        record = load(path)
        if record.get("split_role") != "development":
            raise RuntimeError("non-development record in diagnostic run")
        footprint = [tuple(p) for p in record["ego_footprint_vehicle_m"]]
        side = record["side"]
        dense = _boundary(record, side, dense=True)
        sparse = (dense[::oracle_sampling_stride] if oracle_sampling_stride is not None
                  else _boundary(record, side, dense=False))
        if oracle_sampling_stride is not None and dense[-1] not in sparse:
            sparse.append(dense[-1])
        truth_clearance = _clearance(dense, footprint, side)
        curve_clearance = _clearance(sparse, footprint, side)
        old_clearance, old_points, _ = _phase_b_oracle(record, side, profile, footprint)
        old_left, _, old_left_y = _phase_b_oracle(record, "left", profile, footprint)
        old_right, _, old_right_y = _phase_b_oracle(record, "right", profile, footprint)
        dense_offset, heading_error = _actual_center_offset(
            _boundary(record,"left",dense=True),_boundary(record,"right",dense=True))
        if oracle_sampling_stride is None:
            sparse_left = _boundary(record,"left",dense=False)
            sparse_right = _boundary(record,"right",dense=False)
        else:
            sparse_left = _boundary(record,"left",dense=True)[::oracle_sampling_stride]
            sparse_right = _boundary(record,"right",dense=True)[::oracle_sampling_stride]
        sparse_offset, _ = _actual_center_offset(sparse_left, sparse_right)
        old_offset = -(old_left_y+old_right_y)/2 if old_left_y is not None and old_right_y is not None else None
        def to_intrusion(clearance: float | None) -> float | None:
            return -clearance if clearance is not None else None
        def direction(offset: float | None) -> str | None:
            return "right" if offset is not None and offset > 0 else "left" if offset is not None and offset < 0 else None
        line = {
            "sample_id": record["sample_id"], "scenario": record["scenario"], "side": side,
            "requested_offset_cm": record["target_offset_cm"],
            "actual_frame_offset_cm": record["actual_frame_offset_cm"],
            "actual_center_offset_m": dense_offset,
            "actual_heading_error_deg": heading_error,
            "lane_width_m": record["lane_width_m"],
            "footprint_lane_local_xy_m": footprint,
            "dense_boundary_lane_local_xy_m": dense,
            "sparse_boundary_lane_local_xy_m": sparse,
            "phase_b_projected_point_count": old_points,
            "ground_truth_intrusion_m": to_intrusion(truth_clearance),
            "phase_b_intrusion_m": to_intrusion(old_clearance),
            "curve_aware_intrusion_m": to_intrusion(curve_clearance),
            "phase_b_abs_error_m": abs(old_clearance-truth_clearance) if old_clearance is not None and truth_clearance is not None else None,
            "curve_aware_abs_error_m": abs(curve_clearance-truth_clearance) if curve_clearance is not None and truth_clearance is not None else None,
            "crossing_ground_truth": crossing_at_five_cm(-truth_clearance) if truth_clearance is not None else None,
            "crossing_phase_b": crossing_at_five_cm(-old_clearance) if old_clearance is not None else None,
            "crossing_curve_aware": crossing_at_five_cm(-curve_clearance) if curve_clearance is not None else None,
            "ground_truth_correction_direction": direction(dense_offset),
            "phase_b_correction_direction": direction(old_offset),
            "curve_aware_correction_direction": direction(sparse_offset),
            "reason_codes": [] if truth_clearance is not None and curve_clearance is not None else ["INVALID_GEOMETRY"],
            "image_sha256": record["image_sha256"],
        }
        diagnostic.append(line)
        save_new(run_root / "ground_truth" / output_label / (record["sample_id"] + ".json"), line)
    grouped = defaultdict(list)
    for row in diagnostic:
        grouped["overall"].append(row)
        grouped["scenario:"+row["scenario"]].append(row)
        grouped["side:"+row["side"]].append(row)
    result = {
        "split_role": "development", "sample_count": len(diagnostic),
        "ground_truth_type": "dense_0.25m_OpenDRIVE_boundary_and_actual_actor_footprint",
        "phase_b_method": "projected in-front points + y(x) line interpolation/extrapolation",
        "curve_aware_method": ("sparse_2.5m local polyline signed corner clearance" if oracle_sampling_stride is None
                               else f"OpenDRIVE 0.25m reference subsampled every {oracle_sampling_stride} points for local polyline"),
        "oracle_sampling_stride": oracle_sampling_stride,
        "crossing_policy": "intrusion_m > 0.05 + 1e-6",
        "metrics": {key: {mode: metric(rows, mode) for mode in ("phase_b", "curve_aware")}
                    for key, rows in grouped.items()},
        "limitations": ["dense/sparse both derive from OpenDRIVE, so shared map error is not measured",
                        "heading correction direction uses commanded pose metadata and is not independent geometry evidence"],
    }
    save_new(run_root / "metrics" / (output_label + ".json"), result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--oracle-sampling-stride", type=int)
    parser.add_argument("--output-label", default="oracle_diagnostic")
    args = parser.parse_args()
    if args.oracle_sampling_stride is not None and args.oracle_sampling_stride < 2:
        parser.error("--oracle-sampling-stride must be at least 2")
    result = diagnose(args.run_root, oracle_sampling_stride=args.oracle_sampling_stride,
                      output_label=args.output_label)
    print(json.dumps({"sample_count": result["sample_count"], "metrics": result["metrics"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
