"""Post-hoc Town04 RGB-prediction identity/paint audit; never an APK predictor.

Semantic RoadLine is consulted only *after* frozen RGB inference. A nearest
RoadLine pixel may belong to another lane, so distances are diagnostic only.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

import cv2
import numpy as np

from scripts.validate_quan_carla_roadline_dynamic import sha, validate_capture


SELECTED_QUALITATIVE_FRAMES = (0, 1, 8, 14, 15, 22, 29)


def _near_lateral(points: list, near_min_m: float = 2.0,
                  near_max_m: float = 15.0) -> float | None:
    values = []
    for point in points:
        if (not isinstance(point, (list, tuple)) or len(point) < 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                           and math.isfinite(v) for v in point[:2])):
            raise ValueError("invalid ground point")
        if near_min_m <= point[0] <= near_max_m:
            values.append(float(point[1]))
    return statistics.median(values) if values else None


def classify_pair(prediction: dict, *, center_epsilon_m: float = 0.1) -> dict:
    """Check vehicle-side geometry, not lane identity or physical clearance."""
    if center_epsilon_m <= 0 or not math.isfinite(center_epsilon_m):
        raise ValueError("invalid center epsilon")
    lanes = prediction.get("pixel_lanes")
    left = prediction.get("left_ground_points_m")
    right = prediction.get("right_ground_points_m")
    if not all(isinstance(value, list) for value in (lanes, left, right)):
        raise ValueError("invalid prediction geometry")
    if int(bool(left)) + int(bool(right)) > len(lanes):
        raise ValueError("selected boundary count exceeds pixel lanes")
    y_left, y_right = _near_lateral(left), _near_lateral(right)
    if left and right:
        if y_left is None or y_right is None:
            status, reasons = "NO_NEARFIELD_REFERENCE", ["NO_NEARFIELD_REFERENCE"]
        elif abs(y_left) <= center_epsilon_m or abs(y_right) <= center_epsilon_m:
            status, reasons = "NEAR_CENTER_AMBIGUOUS", ["NEAR_CENTER_AMBIGUOUS"]
        elif y_left > 0 and y_right < 0:
            status, reasons = "CROSS_SIDE_PAIR_CANDIDATE", []
        elif y_left * y_right > 0:
            status, reasons = "SAME_SIDE_PAIR_REJECTED", ["BOTH_BOUNDARIES_ON_SAME_VEHICLE_SIDE"]
        else:
            status, reasons = "SIDE_ORDER_INCONSISTENT", ["SIDE_ORDER_INCONSISTENT"]
    elif left or right:
        status, reasons = "ONE_BOUNDARY_ONLY", ["ONE_BOUNDARY_ONLY", "IDENTITY_UNVERIFIED"]
    else:
        status, reasons = "NO_BOUNDARY", ["NO_BOUNDARY"]
    return {"identity_status": status, "reason_codes": reasons,
            "near_lateral_left_m": y_left, "near_lateral_right_m": y_right,
            "cross_side_candidate": status == "CROSS_SIDE_PAIR_CANDIDATE",
            "numeric_ready": False}


def lane_paint_distances(lanes: list, mask: np.ndarray) -> list[float]:
    """Nearest *any* RoadLine distance in pixels; not a side/identity match."""
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("mask must be uint8 grayscale")
    if not np.any(mask):
        return []
    distances = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    height, width = mask.shape
    result = []
    for lane in lanes:
        for point in lane:
            if (not isinstance(point, (list, tuple)) or len(point) < 2
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                               and math.isfinite(v) for v in point[:2])):
                raise ValueError("invalid pixel lane point")
            x, y = (round(float(point[0])), round(float(point[1])))
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError("predicted pixel outside original image")
            result.append(float(distances[y, x]))
    return result


def _read_image(path: Path, flags: int) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"image decode failed: {path}")
    return image


def _overlay(rgb: np.ndarray, mask: np.ndarray, lanes: list,
             label: str) -> np.ndarray:
    image = rgb.copy()
    active = mask != 0
    image[active] = (image[active].astype(np.float32) * 0.55
                     + np.array([255, 255, 0]) * 0.45).astype(np.uint8)
    for index, lane in enumerate(lanes):
        if lane:
            points = np.rint(np.asarray(lane, dtype=float)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(image, [points], False,
                          (0, 0, 255) if index % 2 == 0 else (0, 255, 0), 3)
    cv2.putText(image, label, (18, 38), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (255, 255, 255), 2)
    return image


def audit(capture_report_path: Path, inference_manifest_path: Path,
          output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    validated = validate_capture(capture_report_path)
    capture = json.loads(capture_report_path.read_text(encoding="utf-8"))
    inference = json.loads(inference_manifest_path.read_text(encoding="utf-8"))
    if (validated["status"] != "READY_FOR_SIMULATOR_DIAGNOSTIC"
            or capture.get("map") != "Carla/Maps/Town04_Opt"
            or inference.get("status") != "PREDICTION_COMPLETE"
            or inference.get("schema") != "quan-rgb-only-clrnet-dynamic-inference-v1"
            or inference.get("capture_report_sha256") != sha(capture_report_path)
            or "semantic RoadLine" not in inference.get("predictor_excluded_inputs", [])):
        raise RuntimeError("Town04 frozen RGB/source binding mismatch")
    prediction_dir = inference_manifest_path.parent / "predictions"
    paths = sorted(prediction_dir.glob("*.json"))
    expected = {row["sample_id"] + ".json" for row in capture["rows"]}
    if {path.name for path in paths} != expected:
        raise RuntimeError("prediction coverage mismatch")
    listing = hashlib.sha256("".join(
        path.name + ":" + sha(path) + "\n" for path in paths
    ).encode()).hexdigest()
    if listing != inference["prediction_listing_sha256"]:
        raise RuntimeError("prediction listing hash mismatch")
    predictions = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in paths}
    rows, overlays = [], []
    output_dir.mkdir(parents=True)
    for source in capture["rows"]:
        sample = source["sample_id"]
        prediction = predictions[sample]
        mask_name, rgb_name = sample + "_roadline_mask.png", sample + "_rgb.png"
        mask_path, rgb_path = capture_report_path.parent / mask_name, capture_report_path.parent / rgb_name
        if (prediction.get("sample_id") != sample
                or prediction.get("frame_index") != source["frame_index"]
                or prediction.get("timestamp_ns") != source["timestamp_ns"]
                or prediction.get("image_sha256") != source["files"][rgb_name]
                or prediction.get("model_sha256") != inference["model_sha256"]
                or sha(mask_path) != source["files"][mask_name]):
            raise RuntimeError(f"prediction/mask source binding mismatch: {sample}")
        mask = _read_image(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask.shape != (capture["camera"]["height"], capture["camera"]["width"]):
            raise RuntimeError(f"mask shape mismatch: {sample}")
        identity = classify_pair(prediction)
        distances = lane_paint_distances(prediction["pixel_lanes"], mask)
        rows.append({"sample_id": sample, "frame_index": source["frame_index"],
                     "timestamp_ns": source["timestamp_ns"], **identity,
                     "predicted_lane_count": len(prediction["pixel_lanes"]),
                     "paint_point_count": len(distances),
                     "nearest_any_paint_median_px": statistics.median(distances) if distances else None,
                     "nearest_any_paint_p95_px": float(np.percentile(distances, 95)) if distances else None})
        if source["frame_index"] in SELECTED_QUALITATIVE_FRAMES:
            if sha(rgb_path) != source["files"][rgb_name]:
                raise RuntimeError(f"RGB source hash mismatch: {sample}")
            rgb = _read_image(rgb_path, cv2.IMREAD_COLOR)
            if rgb.shape[:2] != mask.shape:
                raise RuntimeError(f"RGB shape mismatch: {sample}")
            name = sample + "_overlay.png"
            ok, encoded = cv2.imencode(".png", _overlay(
                rgb, mask, prediction["pixel_lanes"],
                f"{sample} | {identity['identity_status']}"))
            if not ok:
                raise RuntimeError(f"overlay encode failed: {sample}")
            path = output_dir / name
            path.write_bytes(encoded.tobytes())
            overlays.append({"sample_id": sample, "path": str(path), "sha256": sha(path)})
    records = output_dir / "identity_records.jsonl"
    with records.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    counts = Counter(row["identity_status"] for row in rows)
    summary = {
        "schema": "quan-rgb-identity-paint-audit-v1",
        "status": "DEVELOPMENT_DIAGNOSTIC_ONLY",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "capture_report_sha256": sha(capture_report_path),
        "inference_manifest_sha256": sha(inference_manifest_path),
        "prediction_listing_sha256": listing,
        "script_sha256": sha(Path(__file__)),
        "frame_count": len(rows), "identity_status_counts": dict(counts),
        "cross_side_candidate_count": counts["CROSS_SIDE_PAIR_CANDIDATE"],
        "numeric_gate_status": "NOT_EVALUATED_NO_INDEPENDENT_GT",
        "nearest_paint_scope": "any RoadLine pixel; NOT lane identity or ground truth",
        "qualitative_selection": {"rule": "fixed development frame indices; not a metric sample",
                                  "indices": list(SELECTED_QUALITATIVE_FRAMES)},
        "overlays": overlays,
        "records_path": str(records), "records_sha256": sha(records),
        "physical_ground_truth": False, "warning_enabled": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-report", type=Path, required=True)
    parser.add_argument("--inference-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.capture_report, args.inference_manifest, args.output_dir)
    print(json.dumps({"status": result["status"], "frame_count": result["frame_count"],
                      "identity_status_counts": result["identity_status_counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
