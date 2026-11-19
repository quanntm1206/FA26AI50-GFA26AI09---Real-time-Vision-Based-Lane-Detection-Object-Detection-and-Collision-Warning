"""Read-only Phase D near-field experiment on the frozen CARLA development split.

No model inference, decoder tuning, checkpoint updates, or final-split reads.
The D2 uncertainty is a conservative stress *proxy*, not calibrated coverage.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from adas_baselines.lane.curve_geometry import CurveGeometryError, crossing_at_five_cm, footprint_clearance_to_boundary
from adas_baselines.lane.intrusion import CameraProfile
from scripts.evaluate_quan_carla_metric import ground_from_pixels


POLICY = {
    "min_observed_points": 6,
    "min_observed_span_m": 3.0,
    "local_fit_span_m": 8.0,
    "max_continuation_gap_m": 8.0,
    "max_fit_rms_m": 0.20,
    "max_curvature_per_m": 0.15,
    "max_abs_tangent": 1.0,
    "d2_max_uncertainty_proxy_m": 0.10,
    "calibration_stress_pitch_deg": 0.25,
    "calibration_stress_height_m": 0.05,
    "crossing_threshold_m": 0.05,
    "crossing_epsilon_m": 1e-6,
    "urgent_diagnostic_intrusion_m": 0.20,
    "development_gate": {"mae_m": 0.10, "p95_abs_m": 0.20, "crossing_f1": 0.90},
}
PHASE_C_DEVELOPMENT_MANIFEST_SHA256 = "d25f8bead99f46e0062151bdd34bff17656e963cb0bace0c05bd1244564c7bdd"


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], q: float) -> float | None:
    return sorted(values)[math.ceil(q * len(values)) - 1] if values else None


def interpolate(points: list[list[float]] | list[tuple[float, ...]], x: float) -> float | None:
    ordered = sorted((float(p[0]), float(p[1])) for p in points)
    for a, b in zip(ordered, ordered[1:]):
        if a[0] <= x <= b[0] and b[0] - a[0] > 1e-6:
            return a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
    return None


@dataclass(frozen=True)
class Fit:
    coefficients: tuple[float, float, float]
    rms_m: float
    curvature_per_m: float
    observed_min_x_m: float
    observed_max_x_m: float
    local_span_m: float

    def y(self, x: float) -> float:
        a, b, c = self.coefficients
        return a * x * x + b * x + c


def local_fit(points: list[list[float]], footprint_min_x_m: float) -> tuple[Fit | None, list[str]]:
    xy = sorted((float(p[0]), float(p[1])) for p in points if len(p) >= 2 and all(math.isfinite(float(v)) for v in p[:2]))
    # Deduplicate x before fitting; dense points must not overweight repeated samples.
    xy = [(x, statistics.mean(y for xx, y in xy if abs(xx - x) < 1e-5)) for x in sorted({x for x, _ in xy})]
    if len(xy) < POLICY["min_observed_points"]:
        return None, ["INSUFFICIENT_OBSERVED_POINTS"]
    first, last = xy[0][0], xy[-1][0]
    gap = max(0.0, first - footprint_min_x_m)
    if gap > POLICY["max_continuation_gap_m"]:
        return None, ["CONTINUATION_GAP_EXCEEDS_LIMIT"]
    subset = [(x, y) for x, y in xy if x <= first + POLICY["local_fit_span_m"]]
    span = subset[-1][0] - subset[0][0]
    if span < POLICY["min_observed_span_m"]:
        return None, ["INSUFFICIENT_OBSERVED_SPAN"]
    # Fixed 0.25 m support bins avoid a densely sampled first metre dominating the fit.
    bins: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for x, y in subset:
        bins[int((x - first) / 0.25)].append((x, y))
    support = [(statistics.mean(x for x, _ in bucket), statistics.mean(y for _, y in bucket)) for bucket in bins.values()]
    if len(support) < POLICY["min_observed_points"]:
        return None, ["INSUFFICIENT_INDEPENDENT_SUPPORT"]
    x0 = np.asarray([p[0] - first for p in support], dtype=float)
    ys = np.asarray([p[1] for p in support], dtype=float)
    a, b, c0 = np.polyfit(x0, ys, 2)
    residual = float(np.sqrt(np.mean((a * x0 * x0 + b * x0 + c0 - ys) ** 2)))
    curvature = float(abs(2 * a) / (1 + b * b) ** 1.5)
    extrapolated_tangent = float(2 * a * (footprint_min_x_m - first) + b)
    if residual > POLICY["max_fit_rms_m"]:
        return None, ["UNSTABLE_FIT_RESIDUAL"]
    if curvature > POLICY["max_curvature_per_m"] or abs(extrapolated_tangent) > POLICY["max_abs_tangent"]:
        return None, ["CURVATURE_OR_TANGENT_OUT_OF_BOUNDS"]
    # Convert polynomial from x-first to global x.
    coefficients = (float(a), float(b - 2 * a * first), float(a * first * first - b * first + c0))
    return Fit(coefficients, residual, curvature, first, last, span), []


def continued_intrusion(fit: Fit, observed: list[list[float]], footprint: list[list[float]], side: str) -> float:
    x0 = min(float(p[0]) for p in footprint)
    x1 = max(float(p[0]) for p in footprint)
    start = x0 - 0.25
    stop = max(x1 + 0.25, fit.observed_min_x_m + 0.25)
    count = math.ceil((stop - start) / 0.25)
    boundary = [(start + i * 0.25, fit.y(start + i * 0.25)) for i in range(count + 1)]
    return -footprint_clearance_to_boundary(boundary, footprint, side=side)


def profile_from_camera(camera: dict[str, Any]) -> CameraProfile:
    return CameraProfile("carla-phase-d", camera["image_width"], camera["image_height"],
        camera["fx_px"], camera["fy_px"], camera["cx_px"], camera["cy_px"],
        tuple(camera["distortion"]), camera["mount_z_m"], -camera["mount_pitch_deg_carla"],
        camera["mount_yaw_deg"], camera["mount_roll_deg"], camera["mount_x_m"], "carla_frozen", 0.0)


def calibration_stress(pred: dict[str, Any], selected: list[list[float]], profile: CameraProfile) -> float | None:
    """Fixed pitch/height perturbation at observed anchor; NOT A73 calibration error."""
    anchor = 10.0
    selected_y = interpolate(selected, anchor)
    if selected_y is None:
        return None
    matches = []
    for lane in pred["pixel_lanes"]:
        projected = ground_from_pixels(lane, profile, in_image_only=True, max_x_m=30)
        value = interpolate(projected, anchor)
        if value is not None:
            matches.append((abs(value - selected_y), lane, value))
    if not matches:
        return None
    _, pixels, base_y = min(matches, key=lambda item: item[0])
    differences = []
    for delta in (-1, 1):
        for field, magnitude in (("camera_pitch_deg", POLICY["calibration_stress_pitch_deg"]),
                                 ("camera_height_m", POLICY["calibration_stress_height_m"])):
            stressed = replace(profile, **{field: getattr(profile, field) + delta * magnitude})
            value = interpolate(ground_from_pixels(pixels, stressed, in_image_only=True, max_x_m=30), anchor)
            if value is None:
                return None
            differences.append(abs(value - base_y))
    return max(differences)


def evaluate_one(pred: dict[str, Any], gt: dict[str, Any], oracle: dict[str, Any], profile: CameraProfile) -> dict[str, Any]:
    side = gt["side"]
    selected = pred[f"{side}_ground_points_m"]
    other = pred[f"{'right' if side == 'left' else 'left'}_ground_points_m"]
    footprint = gt["ego_footprint_vehicle_m"]
    footprint_x = [float(p[0]) for p in footprint]
    nearest_x = min((float(p[0]) for p in selected), default=None)
    gap = max(0.0, nearest_x - min(footprint_x)) if nearest_x is not None else None
    base = {
        "sample_id": gt["sample_id"], "scenario": gt["scenario"], "side": side,
        "offset_cm": gt["target_offset_cm"], "image_path": gt["image_path"],
        "image_sha256": gt["image_sha256"], "timestamp_ns": round(gt["timestamp_seconds"] * 1e9),
        "nearest_visible_selected_x_m": nearest_x, "footprint_x_m": footprint_x,
        "per_corner_extrapolation_gap_m": [max(0.0, nearest_x - x) for x in footprint_x] if nearest_x is not None else [None] * len(footprint_x),
        "extrapolation_gap_m": gap,
        "observed_x_span_m": (max(p[0] for p in selected) - nearest_x) if selected else None,
        "available_boundary_count": int(bool(pred["left_ground_points_m"])) + int(bool(pred["right_ground_points_m"])),
        "selected_boundary_point_count": len(selected),
        "model_lane_confidence": None,
        "model_lane_confidence_reason": "FROZEN_PREDICTION_RECORD_DOES_NOT_EXPORT_CONFIDENCE",
        "p1_p2_not_footprint_metrics": True,
        "ground_truth_intrusion_m": oracle["ground_truth_intrusion_m"],
    }
    output = {}
    try:
        strict = -footprint_clearance_to_boundary(selected, footprint, side=side)
        strict_reasons = []
    except CurveGeometryError as error:
        strict, strict_reasons = None, ["NO_NEAR_FIELD_OBSERVED_COVERAGE", str(error)]
    output["D0"] = {"intrusion_m": strict, "uncertainty_proxy_m": None, "reason_codes": strict_reasons}
    if not selected:
        fit, reasons = None, ["SELECTED_BOUNDARY_UNAVAILABLE"]
    else:
        fit, reasons = local_fit(selected, min(footprint_x))
    stress = calibration_stress(pred, selected, profile) if fit else None
    base["fit_rms_m"] = fit.rms_m if fit else None
    base["fit_curvature_per_m"] = fit.curvature_per_m if fit else None
    base["calibration_stress_delta_m_at_10m"] = stress
    base["calibration_stress_is_proxy"] = True
    if fit:
        try:
            d1 = continued_intrusion(fit, selected, footprint, side)
        except CurveGeometryError as error:
            d1, reasons = None, ["CONTINUED_GEOMETRY_INVALID", str(error)]
    else:
        d1 = None
    output["D1"] = {"intrusion_m": d1, "uncertainty_proxy_m": None, "reason_codes": reasons}
    if fit and d1 is not None and stress is not None:
        # Curvature term penalizes unobserved bend; this is deliberately not a calibrated CI.
        uncertainty = fit.rms_m + 0.5 * fit.curvature_per_m * (gap or 0) ** 2 + stress
        d2_reasons = [] if uncertainty <= POLICY["d2_max_uncertainty_proxy_m"] else ["UNCERTAINTY_PROXY_ABOVE_10CM"]
        d2 = d1 if not d2_reasons else None
    else:
        uncertainty, d2 = None, None
        d2_reasons = reasons or ["CALIBRATION_STRESS_UNAVAILABLE"]
    output["D2"] = {"intrusion_m": d2, "uncertainty_proxy_m": uncertainty, "reason_codes": d2_reasons}
    if not other:
        for variant in output.values():
            variant["reason_codes"] = variant["reason_codes"] + ["ONE_BOUNDARY_ONLY_NO_CENTER_CORRECTION"]
    base["variants"] = output
    return base


def summarize(rows: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    valid = [(row, row["variants"][variant]) for row in rows if row["variants"][variant]["intrusion_m"] is not None]
    errors = [item["intrusion_m"] - row["ground_truth_intrusion_m"] for row, item in valid]
    tp = fp = fn = urgent_fp = 0
    for row in rows:
        truth = crossing_at_five_cm(row["ground_truth_intrusion_m"])
        estimate = row["variants"][variant]["intrusion_m"]
        predicted = crossing_at_five_cm(estimate) if estimate is not None else False
        tp += int(truth and predicted)
        fp += int(not truth and predicted)
        fn += int(truth and not predicted)
        urgent_fp += int(not truth and estimate is not None and estimate > POLICY["urgent_diagnostic_intrusion_m"])
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    uncertainties = [row["variants"][variant]["uncertainty_proxy_m"] for row in rows if row["variants"][variant]["uncertainty_proxy_m"] is not None]
    return {"samples": len(rows), "valid": len(valid), "coverage": len(valid) / len(rows),
        "unknown_rate": 1 - len(valid) / len(rows), "mae_m": statistics.mean(map(abs, errors)) if errors else None,
        "rmse_m": math.sqrt(statistics.mean(e * e for e in errors)) if errors else None,
        "p95_abs_m": percentile(list(map(abs, errors)), 0.95),
        "crossing_tp": tp, "crossing_fp": fp, "crossing_fn": fn,
        "crossing_precision": precision, "crossing_recall": recall, "crossing_f1": f1,
        "false_positive_urgent_diagnostic_count": urgent_fp,
        "false_positive_urgent_diagnostic_rate_all_frames": urgent_fp / len(rows),
        "uncertainty_proxy_available": len(uncertainties),
        "uncertainty_proxy_p95_m": percentile(uncertainties, 0.95)}


def gap_bin(row: dict[str, Any]) -> str:
    gap = row["extrapolation_gap_m"]
    if gap is None:
        return "none"
    if gap <= 2: return "0_2m"
    if gap <= 4: return "2_4m"
    if gap <= 6: return "4_6m"
    if gap <= 8: return "6_8m"
    return "over_8m"


def render_gallery_case(source: Path, output: Path, model: str, row: dict[str, Any], category: str) -> Path:
    image_path = Path(row["image_path"])
    if sha(image_path) != row["image_sha256"]:
        raise RuntimeError(f"gallery image hash mismatch: {row['sample_id']}")
    pred = read(source / "predictions" / model / (row["sample_id"] + ".json"))
    with Image.open(image_path) as original:
        canvas = original.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for lane in pred["pixel_lanes"]:
        valid = [(float(p[0]), float(p[1])) for p in lane if len(p) >= 2]
        if len(valid) >= 2:
            draw.line(valid, fill=(255, 190, 0), width=5)
    thumb = ImageOps.contain(canvas, (820, 295))
    sheet = Image.new("RGB", (820, 340), "#101827")
    sheet.paste(thumb, ((820 - thumb.width) // 2, 0))
    label = f"{model} | {category} | {row['sample_id']} | D1={row['variants']['D1']['intrusion_m']}"
    ImageDraw.Draw(sheet).text((8, 303), label[:120], fill="white")
    target = output / "gallery" / f"{model}__{category}__{row['sample_id']}.jpg"
    sheet.save(target, quality=88)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source_run.resolve(), args.output_run.resolve()
    if output.exists():
        raise RuntimeError("output run already exists; use a new run ID, never overwrite")
    manifest = read(source / "manifest.json")
    scenarios = read(source / "manifests/scenarios.json")
    if manifest.get("split_role") != "development" or scenarios.get("split_role") != "development":
        raise RuntimeError("Phase D can only read the Phase C development split")
    if sha(source / "manifest.json") != PHASE_C_DEVELOPMENT_MANIFEST_SHA256:
        raise RuntimeError("Phase C development manifest hash mismatch")
    if scenarios.get("sample_count_expected") != 378:
        raise RuntimeError("development source coverage mismatch")
    profile = profile_from_camera(read(source / "config/camera.json"))
    output.mkdir(parents=True)
    (output / "records").mkdir()
    (output / "gallery").mkdir()
    (output / "manifest.json").write_text(json.dumps({"schema": "lane-phase-d-development-v1", "split_role": "development", "source_run": str(source), "source_manifest_sha256": sha(source / "manifest.json"), "source_prediction_hashes": {model: sha(source / "metrics" / f"{model}_decomposition_10m.json") for model in ("clrnet", "laneatt")}, "policy": POLICY, "policy_frozen_before_results": True, "training_or_inference_run": False, "numeric_warning_allowed": False, "temporal_memory": "NOT_IMPLEMENTED_NO_TRUSTED_EGO_MOTION", "metric_scope": "simulator_development_only"}, indent=2) + "\n", encoding="utf-8")
    rows_by_model = {}
    for model in ("clrnet", "laneatt"):
        predictions = sorted((source / "predictions" / model).glob("*.json"))
        if len(predictions) != 378:
            raise RuntimeError(f"{model} prediction coverage mismatch")
        rows = []
        for path in predictions:
            pred = read(path)
            gt = read(source / "ground_truth/records" / path.name)
            oracle = read(source / "ground_truth/oracle_corrected_05m" / path.name)
            if pred["sample_id"] != gt["sample_id"] or pred["image_sha256"] != gt["image_sha256"] or oracle["image_sha256"] != gt["image_sha256"]:
                raise RuntimeError(f"frame identity/hash mismatch: {path.name}")
            rows.append(evaluate_one(pred, gt, oracle, profile))
        rows_by_model[model] = rows
    metrics = {}
    gallery = []
    for model, rows in rows_by_model.items():
        groups = defaultdict(list)
        for row in rows:
            groups["overall"].append(row)
            groups["scenario:" + row["scenario"]].append(row)
            groups["side:" + row["side"]].append(row)
            groups["gap:" + gap_bin(row)].append(row)
            (output / "records" / f"{model}__{row['sample_id']}.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        metrics[model] = {key: {variant: summarize(group, variant) for variant in ("D0", "D1", "D2")} for key, group in groups.items()}
        # Predefined, deterministic gallery categories. These are post-hoc examples, never tuning inputs.
        for category, eligible in (
            ("curve", [r for r in rows if r["scenario"] == "curve_flat_day"]),
            ("slope", [r for r in rows if r["scenario"] == "straight_slope_day"]),
            ("one_boundary", [r for r in rows if r["available_boundary_count"] == 1]),
            ("lane_unavailable_occlusion_unverified", [r for r in rows if r["available_boundary_count"] == 0]),
            ("false_crossing", [r for r in rows if r["variants"]["D1"]["intrusion_m"] is not None and crossing_at_five_cm(r["variants"]["D1"]["intrusion_m"]) and not crossing_at_five_cm(r["ground_truth_intrusion_m"])]),
            ("confident_but_wrong", [r for r in rows if r["variants"]["D2"]["intrusion_m"] is not None and abs(r["variants"]["D2"]["intrusion_m"] - r["ground_truth_intrusion_m"]) > 0.20]),
        ):
            # Select a reproducible first ID, not an extreme chosen to dramatize the failure.
            for row in sorted(eligible, key=lambda item: item["sample_id"])[:3]:
                rendered = render_gallery_case(source, output, model, row, category)
                gallery.append({"model": model, "category": category, "sample_id": row["sample_id"],
                    "image_path": row["image_path"], "image_sha256": row["image_sha256"],
                    "rendered_path": str(rendered), "rendered_sha256": sha(rendered),
                    "record_path": str(output / "records" / f"{model}__{row['sample_id']}.json"),
                    "caption": "Development diagnostic; occlusion is unverified where lane is unavailable."})
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (output / "failure_gallery.json").write_text(json.dumps({"schema": "lane-phase-d-gallery-v1", "selection": "first three sorted sample IDs per predefined category/model; no tuning", "cases": gallery}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "models": {model: {v: metrics[model]["overall"][v] for v in ("D0", "D1", "D2")} for model in rows_by_model}}))


if __name__ == "__main__":
    main()
