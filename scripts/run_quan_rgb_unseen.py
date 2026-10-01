"""One-shot Town05 RGB-only inference for no-pruning, R1b, and S0b.

CARLA labels/mask/map/pose/depth are not loaded. Evaluation is separate.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.associate_quan_rgb_proposals import CausalRgbSelector
from scripts.filter_quan_rgb_road_context import (calibrate_road_context,
                                                  score_candidate_context)
from scripts.infer_quan_rgb_paint_candidates import extract_candidates
from scripts.validate_quan_carla_roadline_dynamic import sha


def select_unseen_candidates(rgb: np.ndarray, candidates: list[dict], *,
                             timestamp_ns: int, thresholds: dict,
                             baseline: CausalRgbSelector,
                             context: CausalRgbSelector) -> dict:
    scores = [score_candidate_context(rgb, candidate, thresholds)
              for candidate in candidates]
    passed = [index for index, score in enumerate(scores) if score["accepted"]]
    base = baseline.select(candidates, timestamp_ns=timestamp_ns,
                           image_width=rgb.shape[1])
    filtered = context.select([candidates[index] for index in passed],
                              timestamp_ns=timestamp_ns, image_width=rgb.shape[1])
    return {"baseline_selected_indices": base["selected_indices"],
            "baseline_reason_codes": base["reason_codes"],
            "context_selected_indices": sorted(passed[index]
                                               for index in filtered["selected_indices"]),
            "context_reason_codes": filtered["reason_codes"],
            "context_scores": scores}


def run(protocol_path: Path, capture_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; one-shot run only")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-lane-s4-unseen-protocol-v1"
            or protocol.get("status") != "LOCKED_BEFORE_CAPTURE"
            or protocol.get("one_shot") is not True
            or protocol.get("town10hd_sealed") is not True
            or protocol.get("warning_enabled") is not False
            or capture.get("schema") != "quan-carla-roadline-depth-dynamic-v2"
            or capture.get("status") != "CAPTURE_COMPLETE"
            or capture.get("map") != "Carla/Maps/Town05_Opt"
            or capture.get("frame_count") != 30
            or capture.get("warning_enabled") is not False):
        raise RuntimeError("unseen protocol/capture mismatch")
    if (capture["route"]["road_id"] != protocol["route"]["road_id"]
            or capture["route"]["lane_id"] != protocol["route"]["lane_id"]
            or capture["route"]["station_m"] != protocol["route"]["station_m"]
            or capture["episode_id"] != "right__cross"
            or capture["seed"] != 201
            or capture["image_bytes"] > protocol["budget"]["maximum_new_image_bytes"]
            or capture["elapsed_seconds"] > protocol["budget"]["capture_max_seconds"]):
        raise RuntimeError("unseen route/budget mismatch")
    s0b_path = Path(protocol["s0b"]["path"])
    if sha(s0b_path) != protocol["s0b"]["sha256"]:
        raise RuntimeError("S0b protocol hash mismatch")
    if [row["frame_index"] for row in capture["rows"]] != list(range(30)):
        raise RuntimeError("unseen frame order mismatch")
    output_dir.mkdir(parents=True)
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir()
    baseline = CausalRgbSelector()
    context = CausalRgbSelector()
    thresholds = None
    paths = []
    try:
        for row in capture["rows"]:
            sample = row["sample_id"]
            image_name = sample + "_rgb.png"
            image_path = capture_path.parent / image_name
            if sha(image_path) != row["files"][image_name]:
                raise RuntimeError(f"unseen RGB hash mismatch: {sample}")
            rgb = np.array(Image.open(image_path).convert("RGB"))
            if rgb.shape[:2] != (capture["camera"]["height"],
                                 capture["camera"]["width"]):
                raise RuntimeError("unseen RGB shape mismatch")
            if thresholds is None:
                thresholds = calibrate_road_context(rgb)
            candidates = extract_candidates(rgb[:, :, ::-1].copy())
            result = select_unseen_candidates(
                rgb, candidates, timestamp_ns=row["timestamp_ns"],
                thresholds=thresholds, baseline=baseline, context=context)
            record = {"schema": "quan-s4-unseen-rgb-candidate-comparison-v1",
                      "sample_id": sample, "frame_index": row["frame_index"],
                      "timestamp_ns": row["timestamp_ns"],
                      "image_sha256": row["files"][image_name],
                      "candidate_count": len(candidates), "candidates": candidates,
                      "no_pruning_indices": list(range(len(candidates))),
                      **result, "warning_enabled": False, "numeric_ready": False}
            path = pred_dir / (sample + ".json")
            with path.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, allow_nan=False)
                stream.write("\n")
            paths.append(path)
        listing = hashlib.sha256("".join(
            path.name + ":" + sha(path) + "\n" for path in paths
        ).encode()).hexdigest()
        summary = {"schema": "quan-s4-unseen-rgb-inference-manifest-v1",
                   "status": "PREDICTION_COMPLETE",
                   "created_at_utc": datetime.now(timezone.utc).isoformat(),
                   "protocol_sha256": sha(protocol_path),
                   "capture_sha256": sha(capture_path),
                   "s0b_sha256": sha(s0b_path), "script_sha256": sha(Path(__file__)),
                   "frame_count": len(paths), "rgb_calibration": thresholds,
                   "prediction_listing_sha256": listing,
                   "predictor_inputs": ["RGB", "candidate geometry", "causal timestamps"],
                   "predictor_excluded_inputs": protocol["predictor_excluded_inputs"],
                   "warning_enabled": False}
        (output_dir / "inference_manifest.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return summary
    except Exception as error:
        (output_dir / "inference_incomplete.json").write_text(json.dumps(
            {"status": "INCOMPLETE", "error": str(error),
             "predictions_saved": len(paths)}, indent=2) + "\n", encoding="utf-8")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.protocol, args.capture, args.output_dir)
    print(json.dumps({"status": result["status"], "frame_count": result["frame_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
