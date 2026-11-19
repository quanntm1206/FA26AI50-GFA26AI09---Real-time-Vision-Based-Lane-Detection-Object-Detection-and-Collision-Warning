"""U2 one-shot RGB-only confirmation on preselected CARLA SoftRainSunset.

Semantic/map/pose/depth are never read by this predictor. No warning output.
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
from scripts.filter_quan_rgb_road_context import calibrate_road_context
from scripts.infer_quan_rgb_paint_candidates import extract_candidates
from scripts.run_quan_rgb_unseen import select_unseen_candidates
from scripts.validate_quan_carla_roadline_dynamic import sha


def validate_weather_capture(protocol: dict, capture: dict) -> None:
    weather = protocol["carla_weather_confirmation"]
    if capture.get("weather") != weather["weather"]:
        raise RuntimeError("weather preset mismatch")
    if (capture.get("schema") != "quan-carla-roadline-depth-dynamic-v2"
            or capture.get("status") != "CAPTURE_COMPLETE"
            or capture.get("map") != "Carla/Maps/" + weather["map"]
            or capture.get("route") != {"road_id": weather["road_id"],
                                        "lane_id": weather["lane_id"],
                                        "station_m": weather["station_m"]}
            or capture.get("frame_count") != weather["frames"]
            or capture.get("seed") != weather["seed"]
            or capture.get("episode_id") != weather["side"] + "__" + weather["maneuver"]
            or capture.get("image_bytes", 0) > weather["max_new_image_bytes"]
            or capture.get("elapsed_seconds", float("inf")) > weather["max_elapsed_seconds"]
            or capture.get("full_semantic_tags_evaluator_only") is not True
            or capture.get("warning_enabled") is not False):
        raise RuntimeError("weather capture protocol mismatch")


def run(protocol_path: Path, capture_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; one-shot run only")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-lane-u0-rgb-robustness-protocol-v1"
            or protocol.get("status") != "SOURCE_CONDITIONS_AND_GATE_LOCKED"
            or protocol.get("carla_weather_confirmation", {}).get("run_exactly_once") is not True
            or protocol.get("warning_enabled") is not False):
        raise RuntimeError("U0b weather protocol invalid")
    validate_weather_capture(protocol, capture)
    if [row["frame_index"] for row in capture["rows"]] != list(range(30)):
        raise RuntimeError("weather frame order mismatch")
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
                raise RuntimeError(f"weather RGB hash mismatch: {sample}")
            rgb = np.array(Image.open(image_path).convert("RGB"))
            if rgb.shape[:2] != (capture["camera"]["height"],
                                 capture["camera"]["width"]):
                raise RuntimeError("weather RGB dimensions mismatch")
            if thresholds is None:
                thresholds = calibrate_road_context(rgb)
            candidates = extract_candidates(rgb[:, :, ::-1].copy())
            selected = select_unseen_candidates(
                rgb, candidates, timestamp_ns=row["timestamp_ns"],
                thresholds=thresholds, baseline=baseline, context=context)
            record = {"schema": "quan-u2-weather-rgb-comparison-v1",
                      "sample_id": sample, "frame_index": row["frame_index"],
                      "timestamp_ns": row["timestamp_ns"],
                      "image_sha256": row["files"][image_name],
                      "weather": capture["weather"],
                      "candidate_count": len(candidates), "candidates": candidates,
                      "no_pruning_indices": list(range(len(candidates))),
                      **selected, "numeric_ready": False, "warning_enabled": False}
            path = pred_dir / (sample + ".json")
            with path.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, allow_nan=False)
                stream.write("\n")
            paths.append(path)
        listing = hashlib.sha256("".join(
            path.name + ":" + sha(path) + "\n" for path in paths
        ).encode()).hexdigest()
        summary = {"schema": "quan-u2-weather-rgb-inference-v1",
                   "status": "PREDICTION_COMPLETE",
                   "created_at_utc": datetime.now(timezone.utc).isoformat(),
                   "claim_scope": "one CARLA SoftRainSunset episode, RGB-only predictor",
                   "protocol_sha256": sha(protocol_path),
                   "capture_sha256": sha(capture_path),
                   "script_sha256": sha(Path(__file__)),
                   "frame_count": len(paths),
                   "prediction_listing_sha256": listing,
                   "rgb_calibration": thresholds,
                   "predictor_inputs": ["RGB", "causal timestamps"],
                   "predictor_excluded_inputs": ["CARLA semantic", "RoadLine mask",
                                                  "map", "pose", "depth", "legal labels"],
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
