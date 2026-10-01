"""U2 evaluator-only visible-paint/scene audit of frozen CARLA weather RGB.

OpenDRIVE and semantic tags are only read after the RGB prediction manifest.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.audit_quan_semantic_proposals import vote_tags
from scripts.evaluate_quan_rgb_stress import (_masks, METHOD_KEYS,
                                               summarize_condition_rows)
from scripts.evaluate_quan_town05_ego_side import assess_methods
from scripts.run_quan_weather_confirmation import validate_weather_capture
from scripts.validate_quan_carla_roadline_dynamic import sha


def weather_gate(reference_ready_frames: int, result: dict, gate: dict) -> bool:
    return (reference_ready_frames >= gate["reference_ready_frames_required_if_weather"]
            and result["two_matched_side_frames"]
            >= gate["weather_two_side_frames_min_if_captured"]
            and result["shifted_match_total"] <= gate["shifted_match_total_max"])


def evaluate(source_lock_path: Path, output_dir: Path) -> dict:
    import carla

    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    lock = json.loads(source_lock_path.read_text(encoding="utf-8"))
    if (lock.get("schema") != "quan-u2-weather-evaluator-sources-v1"
            or lock.get("status") != "EVALUATOR_SOURCES_LOCKED_BEFORE_SCORING"
            or lock.get("evaluator_only") is not True
            or lock.get("warning_enabled") is not False):
        raise RuntimeError("U2 evaluator source lock invalid")
    for name, item in lock.items():
        if isinstance(item, dict) and "path" in item and sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"U2 source hash mismatch: {name}")
    protocol_path = Path(lock["u0b"]["path"])
    capture_path = Path(lock["capture"]["path"])
    inference_path = Path(lock["inference"]["path"])
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    inference = json.loads(inference_path.read_text(encoding="utf-8"))
    validate_weather_capture(protocol, capture)
    if (inference.get("schema") != "quan-u2-weather-rgb-inference-v1"
            or inference.get("status") != "PREDICTION_COMPLETE"
            or inference.get("capture_sha256") != sha(capture_path)
            or inference.get("protocol_sha256") != sha(protocol_path)
            or inference.get("frame_count") != 30
            or inference.get("warning_enabled") is not False):
        raise RuntimeError("weather inference source binding mismatch")
    t0c = json.loads(Path(lock["t0c"]["path"]).read_text(encoding="utf-8"))
    map_source = t0c["map_source"]
    xodr_path = Path(map_source["xodr_path"])
    if (sha(xodr_path) != map_source["xodr_sha256"]
            or sha(Path(map_source["wheel_path"])) != map_source["wheel_sha256"]):
        raise RuntimeError("weather OpenDRIVE/wheel hash mismatch")
    road_map = carla.Map("Town05_Opt", xodr_path.read_text(encoding="utf-8"))
    component_source = json.loads(Path(lock["q0_components"]["path"]).read_text(
        encoding="utf-8"))
    component = component_source["parameters"]
    thresholds = t0c["thresholds_from_q0"]
    pred_dir = inference_path.parent / "predictions"
    paths = sorted(pred_dir.glob("*.json"))
    listing = hashlib.sha256("".join(
        path.name + ":" + sha(path) + "\n" for path in paths
    ).encode()).hexdigest()
    if len(paths) != 30 or listing != inference["prediction_listing_sha256"]:
        raise RuntimeError("weather prediction listing mismatch")
    rows = []
    for frame in capture["rows"]:
        sample = frame["sample_id"]
        pred_path = pred_dir / (sample + ".json")
        prediction = json.loads(pred_path.read_text(encoding="utf-8"))
        rgb_path = capture_path.parent / (sample + "_rgb.png")
        mask_path = capture_path.parent / (sample + "_roadline_mask.png")
        tags_path = capture_path.parent / (sample + "_semantic_tags.png")
        if (sha(rgb_path) != frame["files"][rgb_path.name]
                or sha(mask_path) != frame["files"][mask_path.name]
                or sha(tags_path) != frame["files"][tags_path.name]
                or prediction["sample_id"] != sample
                or prediction["frame_index"] != frame["frame_index"]
                or prediction["timestamp_ns"] != frame["timestamp_ns"]
                or prediction["image_sha256"] != frame["files"][rgb_path.name]
                or prediction["warning_enabled"] is not False):
            raise RuntimeError(f"weather frame/file hash mismatch: {sample}")
        mask = np.array(Image.open(mask_path).convert("L")) == 255
        tags = np.array(Image.open(tags_path), dtype=np.uint8)
        if mask.shape != tags.shape or mask.shape != (capture["camera"]["height"],
                                                       capture["camera"]["width"]):
            raise RuntimeError("weather mask/tag dimensions mismatch")
        assigned = _masks(carla, road_map, capture, frame, mask, component=component)
        votes = [vote_tags(tags, candidate["pixel_points"])
                 for candidate in prediction["candidates"]]
        methods = assess_methods(prediction["candidates"],
                                 {name: prediction[key] for name, key in METHOD_KEYS.items()},
                                 assigned["left_mask"], assigned["right_mask"],
                                 thresholds=thresholds)
        rows.append({"sample_id": sample, "frame_index": frame["frame_index"],
                     "timestamp_ns": frame["timestamp_ns"],
                     "prediction_sha256": sha(pred_path),
                     "rgb_sha256": sha(rgb_path), "mask_sha256": sha(mask_path),
                     "tags_sha256": sha(tags_path),
                     "reference_ready": assigned["left_pixels"] > 0
                                        and assigned["right_pixels"] > 0,
                     "assigned_paint_pixels": {side: assigned[side + "_pixels"]
                                               for side in ("left", "right", "unknown")},
                     "candidate_votes": votes, "methods": methods})
    if [row["frame_index"] for row in rows] != list(range(30)):
        raise RuntimeError("weather frame order mismatch")
    output_dir.mkdir(parents=True)
    records_path = output_dir / "weather_eval_records.jsonl"
    with records_path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    ready = sum(row["reference_ready"] for row in rows)
    methods = {name: summarize_condition_rows(rows, name) for name in METHOD_KEYS}
    gate = protocol["simulator_diagnostic_gate"]
    passed = weather_gate(ready, methods["s0b"], gate)
    summary = {"schema": "quan-u2-weather-visible-paint-diagnostic-v1",
               "status": "WEATHER_DIAGNOSTIC_GATE_PASS" if passed else
                         "WEATHER_DIAGNOSTIC_GATE_FAIL",
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "claim_scope": "one Town05 SoftRainSunset CARLA episode; map-conditioned simulator diagnostic only",
               "weather": capture["weather"], "frame_count": len(rows),
               "reference_ready_frames": ready,
               "methods": methods, "gate": gate, "weather_gate_pass": passed,
               "records_path": str(records_path), "records_sha256": sha(records_path),
               "source_lock_sha256": sha(source_lock_path),
               "capture_sha256": sha(capture_path),
               "inference_sha256": sha(inference_path),
               "script_sha256": sha(Path(__file__)),
               "predictor_used_oracle": False, "warning_enabled": False}
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.source_lock, args.output_dir)
    print(json.dumps({"status": result["status"],
                      "reference_ready_frames": result["reference_ready_frames"],
                      "methods": result["methods"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
