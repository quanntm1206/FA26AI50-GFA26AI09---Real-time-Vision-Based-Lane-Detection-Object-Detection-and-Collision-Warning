"""Fail-closed frozen-detector coverage audit on Town04 RGB-only predictions.

CARLA RoadLine is used only to describe paint visibility after inference, not
as predictor input or human/physical lane ground truth.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha, validate_capture


def classify_observation(prediction: dict) -> dict:
    lanes = prediction.get("pixel_lanes")
    left = prediction.get("left_ground_points_m")
    right = prediction.get("right_ground_points_m")
    if not isinstance(lanes, list) or not isinstance(left, list) or not isinstance(right, list):
        raise RuntimeError("prediction geometry contract invalid")
    left_present, right_present = bool(left), bool(right)
    if int(left_present) + int(right_present) > len(lanes):
        raise RuntimeError("prediction geometry contract inconsistent with lane count")
    if left_present and right_present:
        status, reasons = "BILATERAL_DETECTED", []
    elif left_present or right_present:
        status, reasons = "ONE_BOUNDARY_ONLY", ["ONE_BOUNDARY_ONLY"]
    elif lanes:
        status, reasons = "NO_EGO_BOUNDARY_SELECTED", ["NO_EGO_BOUNDARY_SELECTED"]
    else:
        status, reasons = "NO_BOUNDARY", ["NO_BOUNDARY"]
    return {"geometry_status": status, "reason_codes": reasons,
            "pixel_lane_count": len(lanes),
            "left_selected": left_present, "right_selected": right_present,
            "numeric_ready": False}


def coverage_decision(bilateral_frames: int, total_frames: int) -> dict:
    if total_frames <= 0 or not 0 <= bilateral_frames <= total_frames:
        raise ValueError("invalid coverage counts")
    return {
        "status": "DEVELOPMENT_OBSERVATION_DIAGNOSTIC_ONLY",
        "numeric_gate_status": "NOT_EVALUATED_NO_INDEPENDENT_GT",
        "bilateral_reference_below_90_percent": bilateral_frames / total_frames < 0.90,
    }


def evaluate(capture_report_path: Path, validation_manifest_path: Path,
             inference_manifest_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use a new run_id")
    validated = validate_capture(capture_report_path)
    validation = json.loads(validation_manifest_path.read_text(encoding="utf-8"))
    if (validation.get("status") != "READY_FOR_SIMULATOR_DIAGNOSTIC"
            or validation.get("source_report_sha256") != validated["source_report_sha256"]):
        raise RuntimeError("capture validation binding mismatch")
    capture = json.loads(capture_report_path.read_text(encoding="utf-8"))
    inference = json.loads(inference_manifest_path.read_text(encoding="utf-8"))
    if (inference.get("schema") != "quan-rgb-only-clrnet-dynamic-inference-v1"
            or inference.get("status") != "PREDICTION_COMPLETE"
            or inference.get("provider") != "CUDAExecutionProvider"
            or inference.get("capture_report_sha256") != sha(capture_report_path)
            or inference.get("validation_manifest_sha256") != sha(validation_manifest_path)
            or inference.get("prediction_count") != capture["frame_count"]
            or "CARLA map" not in inference.get("predictor_excluded_inputs", [])):
        raise RuntimeError("frozen RGB inference scope/binding mismatch")
    prediction_dir = inference_manifest_path.parent / "predictions"
    paths = sorted(prediction_dir.glob("*.json"))
    expected_names = {row["sample_id"] + ".json" for row in capture["rows"]}
    if {path.name for path in paths} != expected_names:
        raise RuntimeError("prediction coverage/identity mismatch")
    listing = hashlib.sha256("".join(
        path.name + ":" + sha(path) + "\n" for path in paths
    ).encode("utf-8")).hexdigest()
    if listing != inference["prediction_listing_sha256"]:
        raise RuntimeError("prediction listing hash mismatch")
    by_id = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in paths}
    rows = []
    for source in capture["rows"]:
        sample = source["sample_id"]
        prediction = by_id[sample]
        if (prediction.get("schema") != "quan-rgb-only-clrnet-prediction-v1"
                or prediction.get("sample_id") != sample
                or prediction.get("frame_index") != source["frame_index"]
                or prediction.get("timestamp_ns") != source["timestamp_ns"]
                or prediction.get("image_sha256") != source["files"][sample + "_rgb.png"]
                or prediction.get("model_sha256") != inference["model_sha256"]):
            raise RuntimeError(f"prediction/source binding mismatch: {sample}")
        observation = classify_observation(prediction)
        rows.append({"sample_id": sample, "frame_index": source["frame_index"],
                     "paint_tag_visible": source["roadline_pixels"] > 0,
                     "paint_tag_pixels": source["roadline_pixels"],
                     **observation})
    count = Counter(row["geometry_status"] for row in rows)
    bilateral = count["BILATERAL_DETECTED"]
    any_selected = sum(row["left_selected"] or row["right_selected"] for row in rows)
    decision = coverage_decision(bilateral, len(rows))
    output_dir.mkdir(parents=True)
    record_path = output_dir / "observation_records.jsonl"
    with record_path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    result = {
        "schema": "quan-frozen-rgb-observation-coverage-v1",
        "status": decision["status"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_scope": "Town04 30-frame development coverage; not lane accuracy or physical GT",
        "capture_report_sha256": sha(capture_report_path),
        "validation_manifest_sha256": sha(validation_manifest_path),
        "inference_manifest_sha256": sha(inference_manifest_path),
        "prediction_listing_sha256": listing,
        "model_sha256": inference["model_sha256"],
        "frame_count": len(rows),
        "paint_tag_visible_frames": sum(row["paint_tag_visible"] for row in rows),
        "geometry_status_counts": dict(count),
        "any_ego_boundary_selected_frames": any_selected,
        "bilateral_ego_boundary_frames": bilateral,
        "bilateral_all_frame_coverage": bilateral / len(rows),
        "bilateral_reference_below_90_percent": decision["bilateral_reference_below_90_percent"],
        "numeric_gate_status": decision["numeric_gate_status"],
        "limitations": ["Bilateral observation is a conservative availability proxy, not the official numeric gate",
                        "At crossing, the old right boundary may move left of ego in image/vehicle frame",
                        "No human/independent geometry ground truth or A73 calibration"],
        "records_path": str(record_path), "records_sha256": sha(record_path),
        "physical_ground_truth": False, "metric_intrusion_gate_evaluated": False,
        "warning_enabled": False,
    }
    (output_dir / "summary.json").write_text(json.dumps(
        result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-report", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--inference-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.capture_report, args.validation_manifest,
                      args.inference_manifest, args.output_dir)
    print(json.dumps({"status": result["status"], "frame_count": result["frame_count"],
                      "bilateral": result["bilateral_ego_boundary_frames"],
                      "any_selected": result["any_ego_boundary_selected_frames"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
