"""Evaluator-only CLRNet ONNX CARLA visible-paint diagnostic."""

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
from scripts.validate_quan_carla_roadline_dynamic import sha


def evaluate(lock_path: Path, output_dir: Path) -> dict:
    import carla

    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
    if (lock.get("schema") != "quan-w2-onnx-carla-evaluator-lock-v1"
            or lock.get("status") != "LOCKED_BEFORE_SCORING"
            or lock.get("evaluator_only") is not True
            or lock.get("warning_enabled") is not False):
        raise RuntimeError("W2 evaluator lock mismatch")
    for name, item in lock["sources"].items():
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"W2 source hash mismatch: {name}")
    w3lock = json.loads(Path(lock["sources"]["w3_evaluator_lock"]["path"]).read_text(
        encoding="utf-8"))
    src = w3lock["sources"]
    for name, item in src.items():
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"W3 source drift: {name}")
    manifest_path = Path(lock["sources"]["clrnet_inference"]["path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    capture_path = Path(src["w3_capture"]["path"])
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    if (manifest.get("model") != "clrnet"
            or manifest.get("status") != "CARLA_RGB_PREDICTION_COMPLETE"
            or manifest.get("prediction_record_total") != 30
            or manifest.get("capture_sha256") != sha(capture_path)):
        raise RuntimeError("CLRNet/CARLA scope mismatch")
    paths = sorted(manifest_path.parent.glob("*.json"))
    paths = [p for p in paths if p.name != "inference_manifest.json"]
    listing = hashlib.sha256("".join(p.name + ":" + sha(p) + "\n" for p in paths).encode()).hexdigest()
    if len(paths) != 30 or listing != manifest["prediction_listing_sha256"]:
        raise RuntimeError("CLRNet prediction coverage mismatch")
    q0 = json.loads(Path(src["q0"]["path"]).read_text(encoding="utf-8"))
    component = json.loads(Path(src["q0_components"]["path"]).read_text(
        encoding="utf-8"))["parameters"]
    thresholds = {key: q0["metric"][key] for key in (
        "row_distance_px_max", "min_visible_overlap_rows", "min_paint_row_recall",
        "min_conditional_alignment")}
    road_map = carla.Map("Town05_Opt", Path(src["Town05_OpenDRIVE"]["path"]).read_text(
        encoding="utf-8"))
    rows = []
    for frame in capture["rows"]:
        sample = frame["sample_id"]
        rgb_path = capture_path.parent / (sample + "_rgb.png")
        mask_path = capture_path.parent / (sample + "_roadline_mask.png")
        tags_path = capture_path.parent / (sample + "_semantic_tags.png")
        for path in (rgb_path, mask_path, tags_path):
            if sha(path) != frame["files"][path.name]:
                raise RuntimeError("capture frame hash mismatch")
        pred_path = manifest_path.parent / (sample + ".json")
        pred = json.loads(pred_path.read_text(encoding="utf-8"))
        if (pred["sample_id"] != sample or pred["frame_index"] != frame["frame_index"]
                or pred["timestamp_ns"] != frame["timestamp_ns"]
                or pred["source_rgb_sha256"] != sha(rgb_path)
                or pred["warning_enabled"] is not False):
            raise RuntimeError("CLRNet prediction identity mismatch")
        mask = np.asarray(Image.open(mask_path).convert("L")) == 255
        tags = np.asarray(Image.open(tags_path), dtype=np.uint8)
        assigned = _masks(carla, road_map, capture, frame, mask, component=component)
        assessment = assess_methods(pred["candidates"],
                                    {"all_decoded": pred["selected_indices"]},
                                    assigned["left_mask"], assigned["right_mask"],
                                    thresholds=thresholds)["all_decoded"]
        votes = [vote_tags(tags, c["pixel_points"]) for c in pred["candidates"]]
        rows.append({"sample_id": sample, "frame_index": frame["frame_index"],
                     "reference_ready": assigned["left_pixels"] > 0 and assigned["right_pixels"] > 0,
                     "prediction_sha256": sha(pred_path),
                     "source_rgb_sha256": sha(rgb_path),
                     "candidate_count": pred["candidate_count"],
                     "candidate_votes": votes, "assessment": assessment})
    counts = Counter()
    for row in rows:
        for index in row["assessment"]["selected_original_indices"]:
            counts[row["candidate_votes"][index]["dominant_name"]] += 1
    metrics = {"two_matched_side_frames": sum(len(r["assessment"]["matched_sides"]) == 2
                                              for r in rows),
               "matched_left_frames": sum("left" in r["assessment"]["matched_sides"]
                                          for r in rows),
               "matched_right_frames": sum("right" in r["assessment"]["matched_sides"]
                                           for r in rows),
               "zero_proposal_frames": sum(r["candidate_count"] == 0 for r in rows),
               "unknown_candidate_total": sum(r["assessment"]["unknown_candidate_count"]
                                              for r in rows),
               "duplicate_side_candidate_total": sum(r["assessment"]["duplicate_side_candidate_count"]
                                                     for r in rows),
               "shifted_match_total": sum(r["assessment"]["shifted_match_count"] for r in rows),
               "selected_RoadLine": counts["RoadLine"],
               "selected_Terrain": counts["Terrain"],
               "selected_other": sum(v for k, v in counts.items()
                                     if k not in ("RoadLine", "Terrain"))}
    output_dir.mkdir(parents=True)
    records_path = output_dir / "eval_records.jsonl"
    with records_path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    summary = {"schema": "quan-w2-clrnet-onnx-carla-eval-v1",
               "status": "CARLA_DIAGNOSTIC_ONLY", "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "claim_scope": "one Town05 route37 seed317 episode; no threshold/model selection, real-road GT or warning",
               "frame_count": len(rows),
               "reference_ready_frames": sum(r["reference_ready"] for r in rows),
               "metrics": metrics, "records_path": str(records_path),
               "records_sha256": sha(records_path), "source_lock_sha256": sha(lock_path),
               "script_sha256": sha(Path(__file__)), "predictor_used_oracle": False,
               "warning_enabled": False}
    (output_dir / "summary.json").write_text(json.dumps(
        summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.source_lock, args.output_dir)
    print(json.dumps({"status": result["status"], "metrics": result["metrics"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
