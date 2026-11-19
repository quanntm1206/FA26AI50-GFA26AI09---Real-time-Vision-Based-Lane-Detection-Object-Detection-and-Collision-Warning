"""U1 RGB-only frozen photometric stress across Town04 and Town05.

Transforms are exactly U0b; simulator semantic/map/depth never enter predictor.
No transformed image is used as physical/weather evidence.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.associate_quan_rgb_proposals import CausalRgbSelector
from scripts.filter_quan_rgb_road_context import (calibrate_road_context,
                                                  score_candidate_context)
from scripts.infer_quan_rgb_paint_candidates import extract_candidates
from scripts.validate_quan_carla_roadline_dynamic import sha


CONDITIONS = ("gamma_power_1p4_dark", "gamma_power_0p7_bright", "sat_half")


def apply_transform(rgb: np.ndarray, condition: str) -> np.ndarray:
    if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3
            or rgb.shape[2] != 3 or rgb.dtype != np.uint8):
        raise ValueError("expected uint8 RGB")
    if condition == "gamma_power_1p4_dark":
        return np.rint(255 * (rgb.astype(float) / 255) ** 1.4).astype(np.uint8)
    if condition == "gamma_power_0p7_bright":
        return np.rint(255 * (rgb.astype(float) / 255) ** .7).astype(np.uint8)
    if condition == "sat_half":
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hsv[:, :, 1] = np.rint(hsv[:, :, 1].astype(float) * .5).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    raise ValueError("unknown stress condition")


def run(protocol_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    if (protocol.get("schema") != "quan-lane-u0-rgb-robustness-protocol-v1"
            or protocol.get("status") != "SOURCE_CONDITIONS_AND_GATE_LOCKED"
            or protocol.get("warning_enabled") is not False
            or tuple(x["id"] for x in protocol["synthetic_stress"]["conditions"])
            != CONDITIONS):
        raise RuntimeError("U0b protocol invalid")
    for group in ("source_conditions", "predictor_source", "evaluator_source"):
        for name, item in protocol[group].items():
            if sha(Path(item["path"])) != item["sha256"]:
                raise RuntimeError(f"U0b source hash mismatch: {group}/{name}")
    output_dir.mkdir(parents=True)
    all_paths = []
    combinations = []
    try:
        for source_name, source_info in protocol["source_conditions"].items():
            capture_path = Path(source_info["path"])
            capture = json.loads(capture_path.read_text(encoding="utf-8"))
            if (capture.get("status") != "CAPTURE_COMPLETE"
                    or capture.get("frame_count") != 30
                    or capture.get("map") not in ("Carla/Maps/Town04_Opt",
                                                 "Carla/Maps/Town05_Opt")):
                raise RuntimeError("stress capture scope mismatch")
            for condition in CONDITIONS:
                directory = output_dir / source_name / condition
                directory.mkdir(parents=True)
                r1b = CausalRgbSelector()
                s0b = CausalRgbSelector()
                thresholds = None
                paths = []
                for index, frame in enumerate(capture["rows"]):
                    sample = frame["sample_id"]
                    image_name = sample + "_rgb.png"
                    image_path = capture_path.parent / image_name
                    if (frame["frame_index"] != index
                            or sha(image_path) != frame["files"][image_name]):
                        raise RuntimeError(f"stress RGB/frame hash mismatch: {sample}")
                    original = np.array(Image.open(image_path).convert("RGB"))
                    rgb = apply_transform(original, condition)
                    if rgb.shape[:2] != (capture["camera"]["height"],
                                         capture["camera"]["width"]):
                        raise RuntimeError("stress RGB shape mismatch")
                    if thresholds is None:
                        thresholds = calibrate_road_context(rgb)
                    candidates = extract_candidates(rgb[:, :, ::-1].copy())
                    context = [score_candidate_context(rgb, candidate, thresholds)
                               for candidate in candidates]
                    passed = [j for j, item in enumerate(context) if item["accepted"]]
                    base = r1b.select(candidates, timestamp_ns=frame["timestamp_ns"],
                                      image_width=rgb.shape[1])
                    filtered = s0b.select([candidates[j] for j in passed],
                                          timestamp_ns=frame["timestamp_ns"],
                                          image_width=rgb.shape[1])
                    record = {"schema": "quan-u1-photometric-stress-rgb-prediction-v1",
                              "sample_id": sample, "frame_index": index,
                              "timestamp_ns": frame["timestamp_ns"],
                              "source_rgb_sha256": frame["files"][image_name],
                              "transformed_rgb_raw_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                              "condition": condition, "candidate_count": len(candidates),
                              "candidates": candidates,
                              "no_pruning_indices": list(range(len(candidates))),
                              "baseline_selected_indices": base["selected_indices"],
                              "context_selected_indices": sorted(passed[j] for j in
                                                                 filtered["selected_indices"]),
                              "baseline_reason_codes": base["reason_codes"],
                              "context_reason_codes": filtered["reason_codes"],
                              "context_scores": context,
                              "numeric_ready": False, "warning_enabled": False}
                    path = directory / (sample + ".json")
                    with path.open("x", encoding="utf-8") as stream:
                        json.dump(record, stream, allow_nan=False)
                        stream.write("\n")
                    paths.append(path)
                    all_paths.append(path)
                combinations.append({"source": source_name, "condition": condition,
                                     "capture_sha256": sha(capture_path),
                                     "rgb_calibration": thresholds,
                                     "frame_count": len(paths),
                                     "prediction_listing_sha256": hashlib.sha256("".join(
                                         path.name + ":" + sha(path) + "\n" for path in paths
                                     ).encode()).hexdigest()})
        summary = {"schema": "quan-u1-photometric-stress-inference-v1",
                   "status": "PREDICTION_COMPLETE",
                   "created_at_utc": datetime.now(timezone.utc).isoformat(),
                   "claim_scope": "synthetic photometric stress, not CARLA weather or real-road evidence",
                   "protocol_sha256": sha(protocol_path),
                   "script_sha256": sha(Path(__file__)),
                   "prediction_record_total": len(all_paths),
                   "combinations": combinations,
                   "predictor_inputs": ["transformed RGB", "causal timestamps"],
                   "predictor_excluded_inputs": ["CARLA map", "CARLA pose", "semantic tags",
                                                  "RoadLine mask", "depth", "legal labels"],
                   "warning_enabled": False}
        (output_dir / "inference_manifest.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return summary
    except Exception as error:
        (output_dir / "inference_incomplete.json").write_text(json.dumps(
            {"status": "INCOMPLETE", "error": str(error),
             "records_saved": len(all_paths)}, indent=2) + "\n", encoding="utf-8")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.protocol, args.output_dir)
    print(json.dumps({"status": result["status"],
                      "prediction_record_total": result["prediction_record_total"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
