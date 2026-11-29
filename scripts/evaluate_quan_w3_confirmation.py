"""Evaluator-only W3 visible-paint ego-side and scene-class comparison."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.audit_quan_semantic_proposals import vote_tags
from scripts.evaluate_quan_rgb_stress import _masks
from scripts.evaluate_quan_town05_ego_side import assess_methods
from scripts.run_quan_w3_confirmation import METHODS
from scripts.validate_quan_carla_roadline_dynamic import sha


def aggregate(rows: list[dict], method: str) -> dict:
    counts = Counter()
    for row in rows:
        pred = row["predictions"][method]
        for index in pred["assessment"]["selected_original_indices"]:
            counts[pred["candidate_votes"][index]["dominant_name"]] += 1
    return {"two_matched_side_frames": sum(len(row["predictions"][method]["assessment"]["matched_sides"]) == 2
                                           for row in rows),
            "matched_left_frames": sum("left" in row["predictions"][method]["assessment"]["matched_sides"]
                                       for row in rows),
            "matched_right_frames": sum("right" in row["predictions"][method]["assessment"]["matched_sides"]
                                        for row in rows),
            "zero_proposal_frames": sum(row["predictions"][method]["candidate_count"] == 0
                                        for row in rows),
            "unknown_candidate_total": sum(row["predictions"][method]["assessment"]["unknown_candidate_count"]
                                           for row in rows),
            "shifted_match_total": sum(row["predictions"][method]["assessment"]["shifted_match_count"]
                                       for row in rows),
            "selected_RoadLine": counts["RoadLine"],
            "selected_Terrain": counts["Terrain"],
            "selected_other": sum(count for name, count in counts.items()
                                  if name not in ("RoadLine", "Terrain"))}


def evaluate(lock_path: Path, output_dir: Path) -> dict:
    import carla

    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
    if (lock.get("schema") != "quan-w3-evaluator-source-lock-v1"
            or lock.get("status") != "LOCKED_BEFORE_UNSEEN_SCORING"
            or lock.get("evaluator_only") is not True
            or lock.get("warning_enabled") is not False):
        raise RuntimeError("W3 evaluator lock mismatch")
    sources = lock["sources"]
    for name, item in sources.items():
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"W3 source hash mismatch: {name}")
    protocol = json.loads(Path(sources["w0_protocol"]["path"]).read_text(encoding="utf-8"))
    selection = json.loads(Path(sources["w1_selection"]["path"]).read_text(encoding="utf-8"))
    capture_path = Path(sources["w3_capture"]["path"])
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    inference_path = Path(sources["w3_inference"]["path"])
    inference = json.loads(inference_path.read_text(encoding="utf-8"))
    planned = protocol["unseen_confirmation"]
    if (selection.get("selected_variant") != "contrast16"
            or capture["route"] != {"road_id": planned["road_id"],
                                    "lane_id": planned["lane_id"],
                                    "station_m": planned["station_m"]}
            or capture["seed"] != planned["seed"]
            or capture["weather"] != planned["weather"]
            or capture["frame_count"] != planned["frames"]
            or inference["prediction_record_total"] != 60):
        raise RuntimeError("W3 confirmation identity mismatch")
    q0 = json.loads(Path(sources["q0"]["path"]).read_text(encoding="utf-8"))
    component = json.loads(Path(sources["q0_components"]["path"]).read_text(
        encoding="utf-8"))["parameters"]
    thresholds = {key: q0["metric"][key] for key in (
        "row_distance_px_max", "min_visible_overlap_rows", "min_paint_row_recall",
        "min_conditional_alignment")}
    road_map = carla.Map("Town05_Opt", Path(sources["Town05_OpenDRIVE"]["path"]).read_text(
        encoding="utf-8"))
    directories = {method: inference_path.parent / method for method in METHODS}
    for combo in inference["combinations"]:
        method = combo["method"]
        if method not in METHODS:
            raise RuntimeError("W3 unknown method")
        paths = sorted(directories[method].glob("*.json"))
        listing = hashlib.sha256("".join(
            p.name + ":" + sha(p) + "\n" for p in paths).encode()).hexdigest()
        if len(paths) != 30 or listing != combo["prediction_listing_sha256"]:
            raise RuntimeError("W3 prediction listing mismatch")
    rows = []
    for frame in capture["rows"]:
        sample = frame["sample_id"]
        rgb_path = capture_path.parent / (sample + "_rgb.png")
        mask_path = capture_path.parent / (sample + "_roadline_mask.png")
        tags_path = capture_path.parent / (sample + "_semantic_tags.png")
        for path in (rgb_path, mask_path, tags_path):
            if sha(path) != frame["files"][path.name]:
                raise RuntimeError("W3 capture file hash mismatch")
        mask = np.asarray(Image.open(mask_path).convert("L")) == 255
        tags = np.asarray(Image.open(tags_path), dtype=np.uint8)
        assigned = _masks(carla, road_map, capture, frame, mask, component=component)
        result = {"sample_id": sample, "frame_index": frame["frame_index"],
                  "timestamp_ns": frame["timestamp_ns"],
                  "reference_ready": assigned["left_pixels"] > 0 and assigned["right_pixels"] > 0,
                  "source_rgb_sha256": sha(rgb_path), "roadline_mask_sha256": sha(mask_path),
                  "semantic_tags_sha256": sha(tags_path), "predictions": {}}
        for method in METHODS:
            pred_path = directories[method] / (sample + ".json")
            pred = json.loads(pred_path.read_text(encoding="utf-8"))
            if (pred["method"] != method or pred["sample_id"] != sample
                    or pred["frame_index"] != frame["frame_index"]
                    or pred["timestamp_ns"] != frame["timestamp_ns"]
                    or pred["source_rgb_sha256"] != sha(rgb_path)
                    or pred["warning_enabled"] is not False):
                raise RuntimeError("W3 prediction binding mismatch")
            assessments = assess_methods(pred["candidates"],
                                         {"s0b": pred["context_selected_indices"]},
                                         assigned["left_mask"], assigned["right_mask"],
                                         thresholds=thresholds)
            result["predictions"][method] = {
                "prediction_sha256": sha(pred_path), "candidate_count": pred["candidate_count"],
                "candidate_votes": [vote_tags(tags, c["pixel_points"])
                                    for c in pred["candidates"]],
                "assessment": assessments["s0b"]}
        rows.append(result)
    if len(rows) != 30 or [row["frame_index"] for row in rows] != list(range(30)):
        raise RuntimeError("W3 frame coverage mismatch")
    methods = {method: aggregate(rows, method) for method in METHODS}
    gate = protocol["gate"]
    pass_gate = (sum(row["reference_ready"] for row in rows) == gate["reference_ready_frames_required"]
                 and methods["contrast16"]["two_matched_side_frames"] >= gate["both_side_min_on_new_weather"]
                 and methods["contrast16"]["shifted_match_total"] <= gate["shifted_match_total_max"]
                 and methods["contrast16"]["selected_Terrain"] <= gate["selected_Terrain_total_max"]
                 and methods["contrast16"]["two_matched_side_frames"] >=
                 methods["frozen_hsv"]["two_matched_side_frames"])
    output_dir.mkdir(parents=True)
    records_path = output_dir / "eval_records.jsonl"
    with records_path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    summary = {"schema": "quan-w3-visible-paint-confirmation-v1",
               "status": "CARLA_DIAGNOSTIC_GATE_PASS" if pass_gate else "CARLA_DIAGNOSTIC_GATE_FAIL",
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "claim_scope": "one Town05 route37 seed317 CARLA episode; not road/physical/legal GT",
               "frame_count": 30,
               "reference_ready_frames": sum(row["reference_ready"] for row in rows),
               "methods": methods, "gate": gate, "gate_pass": pass_gate,
               "records_path": str(records_path), "records_sha256": sha(records_path),
               "source_lock_sha256": sha(lock_path), "script_sha256": sha(Path(__file__)),
               "predictor_used_oracle": False, "warning_enabled": False}
    (output_dir / "summary.json").write_text(json.dumps(
        summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.source_lock, args.output_dir)
    print(json.dumps({"status": result["status"], "gate_pass": result["gate_pass"],
                      "methods": result["methods"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
