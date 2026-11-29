"""Source-locked evaluator-only Z3 development gate for frozen RGB proposals."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.evaluate_quan_town05_ego_side import assess_methods
from scripts.lock_quan_z2_validation import local_path
from scripts.validate_quan_carla_roadline_dynamic import sha


def lock_sources(protocol_path: Path, selection_path: Path, inference_path: Path,
                 reference_path: Path, y_lock_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("Z3 evaluator lock exists")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    inference = json.loads(inference_path.read_text(encoding="utf-8"))
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-z1b-rgb-roadline-pilot-protocol-v1"
            or selection.get("status") != "VALIDATION_SELECTED_CHECKPOINT_FROZEN"
            or inference.get("status") != "PREDICTION_COMPLETE"
            or inference.get("record_count") != 60
            or inference.get("selection_sha256") != sha(selection_path)
            or reference.get("status") != "EVALUATOR_ONLY_REFERENCE_READY"
            or reference.get("record_count") != 60
            or reference.get("y_lock_sha256") != sha(y_lock_path)):
        raise RuntimeError("Z3 evaluator source status mismatch")
    sources = {name: {"path": str(path), "sha256": sha(path)} for name, path in (
        ("protocol", protocol_path), ("selection", selection_path),
        ("inference", inference_path), ("reference", reference_path),
        ("y_lock", y_lock_path))}
    report = {"schema": "quan-z3-development-evaluator-lock-v1",
              "status": "LOCKED_BEFORE_SCORING",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "sources": sources,
              "evaluator_only": True, "warning_enabled": False,
              "claim_scope": "previously-seen CARLA development; not independent confirmation"}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def evaluate(lock_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("Z3 evaluation output exists")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if (lock.get("schema") != "quan-z3-development-evaluator-lock-v1"
            or lock.get("status") != "LOCKED_BEFORE_SCORING"
            or lock.get("evaluator_only") is not True
            or lock.get("warning_enabled") is not False):
        raise RuntimeError("Z3 evaluator lock mismatch")
    sources = lock["sources"]
    for item in sources.values():
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError("Z3 evaluator source hash drift")
    protocol = json.loads(Path(sources["protocol"]["path"]).read_text(encoding="utf-8"))
    inference = json.loads(Path(sources["inference"]["path"]).read_text(encoding="utf-8"))
    references = json.loads(Path(sources["reference"]["path"]).read_text(
        encoding="utf-8"))
    y_lock = json.loads(Path(sources["y_lock"]["path"]).read_text(encoding="utf-8"))
    q0_item = y_lock["files"]["q0"]
    if sha(Path(q0_item["path"])) != q0_item["sha256"]:
        raise RuntimeError("Z3 Q0 hash drift")
    q0 = json.loads(Path(q0_item["path"]).read_text(encoding="utf-8"))
    thresholds = {key: q0["metric"][key] for key in (
        "row_distance_px_max", "min_visible_overlap_rows", "min_paint_row_recall",
        "min_conditional_alignment")}
    predictions = {(row["source"], row["sample_id"]): row
                   for row in inference["rows"]}
    if len(predictions) != 60:
        raise RuntimeError("Z3 duplicate prediction identities")
    rows = []
    for reference in references["records"]:
        key = (reference["source"], reference["sample_id"])
        if key not in predictions:
            raise RuntimeError("Z3 prediction coverage mismatch")
        item = predictions[key]
        path = local_path(item["prediction_path"])
        if sha(path) != item["prediction_sha256"]:
            raise RuntimeError("Z3 prediction hash drift")
        pred = json.loads(path.read_text(encoding="utf-8"))
        if (pred["source"] != reference["source"]
                or pred["sample_id"] != reference["sample_id"]
                or pred["frame_index"] != reference["frame_index"]
                or pred["timestamp_ns"] != reference["timestamp_ns"]
                or pred["source_rgb_sha256"] != reference["rgb_sha256"]
                or pred["candidate_count"] != len(pred["candidates"])
                or pred["coordinate_status"] != "VALID"
                or pred["warning_enabled"] is not False):
            raise RuntimeError("Z3 predictor/reference binding mismatch")
        sides = {}
        for side, mask_item in reference["side_masks"].items():
            mask_path = Path(mask_item["path"])
            if sha(mask_path) != mask_item["sha256"]:
                raise RuntimeError("Z3 evaluator side-mask hash drift")
            sides[side] = np.asarray(Image.open(mask_path).convert("L")) == 255
        result = assess_methods(pred["candidates"], {
            "all_decoded": list(range(pred["candidate_count"]))},
            sides["left"], sides["right"], thresholds=thresholds)["all_decoded"]
        rows.append({"source": reference["source"],
                     "sample_id": reference["sample_id"],
                     "frame_index": reference["frame_index"],
                     "prediction_sha256": sha(path),
                     "candidate_count": pred["candidate_count"],
                     "matched_sides": result["matched_sides"],
                     "unknown_candidate_count": result["unknown_candidate_count"],
                     "shifted_match_count": result["shifted_match_count"],
                     "assessments": result["assessments"]})
    if len(rows) != 60:
        raise RuntimeError("Z3 raw score coverage mismatch")
    summaries = {}
    for source in ("Town04_road5", "Town05_road19"):
        group = [row for row in rows if row["source"] == source]
        if len(group) != 30 or [r["frame_index"] for r in group] != list(range(30)):
            raise RuntimeError("Z3 source frame order mismatch")
        summaries[source] = {
            "reference_ready_frames": 30,
            "two_side_frames": sum(len(r["matched_sides"]) == 2 for r in group),
            "left_match_frames": sum("left" in r["matched_sides"] for r in group),
            "right_match_frames": sum("right" in r["matched_sides"] for r in group),
            "unknown_candidates": sum(r["unknown_candidate_count"] for r in group),
            "shifted_match_total": sum(r["shifted_match_count"] for r in group),
            "empty_frames": sum(r["candidate_count"] == 0 for r in group)}
    gate = protocol["development_gate"]
    eligible = all(
        summaries[source]["two_side_frames"] >= gate["min_two_side_frames_each"]
        and summaries[source]["reference_ready_frames"] == gate["reference_ready_each"]
        and summaries[source]["unknown_candidates"] <= gate[
            "unknown_candidates_not_worse_than_best_frozen_each"][source]
        for source in summaries)
    eligible = (eligible and
                sum(row["shifted_match_total"] for row in summaries.values())
                <= gate["shifted_match_total_max"])
    output_dir.mkdir(parents=True)
    raw_path = output_dir / "eval_records.jsonl"
    with raw_path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    report = {"schema": "quan-z3-development-gate-v1",
              "status": "GO_CONFIRMATION_ELIGIBLE" if eligible else "NO_GO_DEVELOPMENT",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "source_lock_sha256": sha(lock_path),
              "script_sha256": sha(Path(__file__)),
              "record_count": len(rows), "summaries": summaries,
              "gate": gate, "confirmation_allowed": eligible,
              "records_path": str(raw_path), "records_sha256": sha(raw_path),
              "claim_scope": "CARLA previously-seen development diagnostic only",
              "warning_enabled": False}
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    lock = sub.add_parser("lock")
    for name in ("protocol", "selection", "inference", "reference", "y-lock", "output"):
        lock.add_argument("--" + name, type=Path, required=True)
    score = sub.add_parser("score")
    score.add_argument("--lock", type=Path, required=True)
    score.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "lock":
        result = lock_sources(args.protocol, args.selection, args.inference,
                              args.reference, args.y_lock, args.output)
        print(json.dumps({"status": result["status"], "sha256": sha(args.output)}))
    else:
        result = evaluate(args.lock, args.output_dir)
        print(json.dumps({"status": result["status"], "summaries": result["summaries"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
