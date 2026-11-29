"""S1/S2 frozen RGB-only road-context gate before R1b causal association.

CARLA semantic, map, pose, depth, Q2 labels and legal labels are not loaded.
The rule is pre-registered in S0b; no numeric/warning output is produced.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.associate_quan_rgb_proposals import CausalRgbSelector
from scripts.infer_quan_rgb_dynamic import select_rgb_records
from scripts.validate_quan_carla_roadline_dynamic import sha


def _channels(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3
            or rgb.dtype != np.uint8):
        raise ValueError("expected uint8 RGB image")
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1].astype(float)
    green_excess = (rgb[:, :, 1].astype(float)
                    - (rgb[:, :, 0].astype(float) + rgb[:, :, 2].astype(float)) / 2)
    return saturation, green_excess


def calibrate_road_context(rgb: np.ndarray) -> dict:
    saturation, green_excess = _channels(rgb)
    height, width = saturation.shape
    if min(height, width) < 100:
        raise ValueError("RGB image too small")
    y0, y1 = round(.6 * height), round(.9 * height)
    x0, x1 = round(.4 * width), round(.6 * width)
    return {"saturation_max": float(np.percentile(saturation[y0:y1, x0:x1], 95) + 10),
            "green_excess_max": float(np.percentile(green_excess[y0:y1, x0:x1], 95) + 10),
            "road_roi_xyxy_px": [x0, y0, x1, y1],
            "calibration_frame_index": 0}


def score_candidate_context(rgb: np.ndarray, candidate: dict,
                            thresholds: dict) -> dict:
    saturation, green_excess = _channels(rgb)
    height, width = saturation.shape
    points = candidate.get("pixel_points")
    if not isinstance(points, list):
        raise ValueError("candidate points missing")
    valid = 0
    roadlike = 0
    for point in points:
        if (not isinstance(point, list) or len(point) != 2
                or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                       or not math.isfinite(value) for value in point)):
            raise ValueError("invalid candidate point")
        x, y = (round(value) for value in point)
        if not (3 <= y < height - 3 and 21 <= x < width - 21):
            continue
        valid += 1
        sides = []
        for offset in (-18, 18):
            xx = x + offset
            median_sat = float(np.median(saturation[y-3:y+4, xx-3:xx+4]))
            median_green = float(np.median(green_excess[y-3:y+4, xx-3:xx+4]))
            sides.append(median_sat <= thresholds["saturation_max"]
                         and median_green <= thresholds["green_excess_max"])
        roadlike += any(sides)
    fraction = roadlike / valid if valid else 0.0
    accepted = valid >= 5 and fraction >= .6
    reason = ("INSUFFICIENT_CONTEXT_POINTS" if valid < 5 else
              "ROAD_CONTEXT_NOT_SUPPORTED" if not accepted else None)
    return {"accepted": accepted, "valid_point_count": valid,
            "roadlike_point_count": roadlike, "roadlike_fraction": fraction,
            "reason_code": reason}


def infer(protocol_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    if (protocol.get("schema") != "quan-lane-s0-rgb-road-context-protocol-v1"
            or protocol.get("status") != "SOURCE_AND_METHOD_LOCKED"
            or protocol.get("warning_enabled") is not False):
        raise RuntimeError("S0b protocol invalid")
    rule = protocol["feature_and_rule"]
    if (rule.get("road_roi_fraction_xyxy") != [.4, .6, .6, .9]
            or "q95" not in rule.get("calibration", "")
            or "60%" not in rule.get("accept_candidate", "")):
        raise RuntimeError("S0b rule mismatch")
    capture_path = Path(protocol["source_refs"]["old_capture"]["path"])
    classical_path = Path(protocol["source_refs"]["classical_manifest"]["path"])
    r1b_path = Path(protocol["source_refs"]["r1b_inference"]["path"])
    for key, path in (("old_capture", capture_path),
                      ("classical_manifest", classical_path),
                      ("r1b_inference", r1b_path)):
        if sha(path) != protocol["source_refs"][key]["sha256"]:
            raise RuntimeError(f"S0b source hash mismatch: {key}")
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    classical = json.loads(classical_path.read_text(encoding="utf-8"))
    r1b = json.loads(r1b_path.read_text(encoding="utf-8"))
    if (capture.get("frame_count") != 30
            or classical.get("capture_report_sha256") != sha(capture_path)
            or classical.get("status") != "PREDICTION_COMPLETE"):
        raise RuntimeError("capture/classical binding mismatch")
    frames = select_rgb_records(capture, capture_path.parent)
    source_dir = classical_path.parent / "predictions"
    paths = sorted(source_dir.glob("*.json"))
    if {path.name for path in paths} != {row["sample_id"] + ".json" for row in frames}:
        raise RuntimeError("source prediction coverage mismatch")
    listing = hashlib.sha256("".join(
        path.name + ":" + sha(path) + "\n" for path in paths
    ).encode()).hexdigest()
    if listing != classical["prediction_listing_sha256"]:
        raise RuntimeError("source prediction hash mismatch")
    source = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in paths}
    selector = CausalRgbSelector()
    output_dir.mkdir(parents=True)
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir()
    out_paths = []
    thresholds = None
    try:
        for frame in frames:
            sample = frame["sample_id"]
            image_path = Path(frame["image_path"])
            if sha(image_path) != frame["image_sha256"]:
                raise RuntimeError(f"RGB image hash mismatch: {sample}")
            rgb = np.array(Image.open(image_path).convert("RGB"))
            if rgb.shape[:2] != (capture["camera"]["height"],
                                 capture["camera"]["width"]):
                raise RuntimeError(f"RGB dimensions mismatch: {sample}")
            if thresholds is None:
                thresholds = calibrate_road_context(rgb)
            original = source[sample]
            if (original["sample_id"] != sample
                    or original["frame_index"] != frame["frame_index"]
                    or original["timestamp_ns"] != frame["timestamp_ns"]
                    or original["image_sha256"] != frame["image_sha256"]):
                raise RuntimeError(f"source record mismatch: {sample}")
            candidates = original["candidates"]
            context = [score_candidate_context(rgb, candidate, thresholds)
                       for candidate in candidates]
            passed = [index for index, result in enumerate(context) if result["accepted"]]
            selected = selector.select([candidates[index] for index in passed],
                                       timestamp_ns=frame["timestamp_ns"],
                                       image_width=capture["camera"]["width"])
            selected_indices = sorted(passed[index] for index in selected["selected_indices"])
            record = {"schema": "quan-rgb-only-road-context-paint-candidates-v1",
                      "sample_id": sample, "frame_index": frame["frame_index"],
                      "timestamp_ns": frame["timestamp_ns"],
                      "image_sha256": frame["image_sha256"],
                      "source_prediction_sha256": sha(source_dir / (sample + ".json")),
                      "original_candidate_count": len(candidates),
                      "selected_candidate_count": len(selected_indices),
                      "selected_original_indices": selected_indices,
                      "rejected_original_indices": sorted(set(range(len(candidates)))
                                                           - set(selected_indices)),
                      "context_results": context,
                      "track_to_candidate": {track: passed[index]
                                             for track, index in selected["track_to_candidate"].items()},
                      "candidates": [candidates[index] for index in selected_indices],
                      "reason_codes": selected["reason_codes"],
                      "lane_identity": "unknown", "numeric_ready": False,
                      "warning_enabled": False}
            path = pred_dir / (sample + ".json")
            with path.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, allow_nan=False)
                stream.write("\n")
            out_paths.append(path)
        out_listing = hashlib.sha256("".join(
            path.name + ":" + sha(path) + "\n" for path in out_paths
        ).encode()).hexdigest()
        summary = {"schema": "quan-rgb-only-pruned-paint-inference-manifest-v1",
                   "status": "PREDICTION_COMPLETE",
                   "created_at_utc": datetime.now(timezone.utc).isoformat(),
                   "method": "S0b RGB one-sided road context then R1b causal association",
                   "claim_scope": "Town04 RGB-only development; no physical/legal ground truth",
                   "s0b_protocol_sha256": sha(protocol_path),
                   "r0_manifest_sha256": r1b["r0_manifest_sha256"],
                   "capture_report_sha256": sha(capture_path),
                   "source_classical_manifest_sha256": sha(classical_path),
                   "source_prediction_listing_sha256": listing,
                   "prediction_listing_sha256": out_listing,
                   "script_sha256": sha(Path(__file__)), "frame_count": len(out_paths),
                   "selected_candidate_total": sum(len(json.loads(path.read_text(
                       encoding="utf-8"))["candidates"]) for path in out_paths),
                   "rgb_calibration": thresholds,
                   "predictor_inputs": protocol["predictor_inputs"],
                   "predictor_excluded_inputs": protocol["predictor_excluded_inputs"],
                   "warning_enabled": False}
        (output_dir / "inference_manifest.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return summary
    except Exception as error:
        (output_dir / "inference_incomplete.json").write_text(json.dumps(
            {"status": "INCOMPLETE", "error": str(error),
             "predictions_saved": len(out_paths)}, indent=2) + "\n", encoding="utf-8")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = infer(args.protocol, args.output_dir)
    print(json.dumps({"status": result["status"], "frame_count": result["frame_count"],
                      "selected_candidate_total": result["selected_candidate_total"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
