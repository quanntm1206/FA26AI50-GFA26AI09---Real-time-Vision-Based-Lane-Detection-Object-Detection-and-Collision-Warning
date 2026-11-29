"""Evaluator-only W1 Town04 development audit of frozen local-contrast predictions."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.audit_quan_semantic_proposals import vote_tags
from scripts.evaluate_quan_rgb_stress import _masks, summarize_condition_rows
from scripts.evaluate_quan_town05_ego_side import assess_methods
from scripts.run_quan_local_contrast import CONDITIONS
from scripts.run_quan_rgb_stress import apply_transform
from scripts.validate_quan_carla_roadline_dynamic import sha


def evaluate(lock_path: Path, output_dir: Path) -> dict:
    import carla

    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
    if (lock.get("schema") != "quan-w1-evaluator-source-lock-v1"
            or lock.get("status") != "LOCKED_BEFORE_DEVELOPMENT_SCORING"
            or lock.get("evaluator_only") is not True
            or lock.get("warning_enabled") is not False):
        raise RuntimeError("W1 evaluator lock mismatch")
    sources = lock["sources"]
    for name, item in sources.items():
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"W1 source hash mismatch: {name}")
    protocol_path = Path(sources["w0_protocol"]["path"])
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    inference_path = Path(sources["w1_inference"]["path"])
    inference = json.loads(inference_path.read_text(encoding="utf-8"))
    capture_path = Path(protocol["development"]["capture_report"])
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    semantic_path = Path(sources["Town04_full_semantic"]["path"])
    semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
    if (sha(capture_path) != protocol["development"]["capture_sha256"]
            or inference["protocol_sha256"] != sha(protocol_path)
            or inference["prediction_record_total"] != 360
            or len(semantic["rows"]) != 30):
        raise RuntimeError("W1 inference/reference registration mismatch")
    q0 = json.loads(Path(sources["q0"]["path"]).read_text(encoding="utf-8"))
    component_summary = json.loads(Path(sources["q0_components"]["path"]).read_text(
        encoding="utf-8"))
    thresholds = {key: q0["metric"][key] for key in (
        "row_distance_px_max", "min_visible_overlap_rows", "min_paint_row_recall",
        "min_conditional_alignment")}
    road_map = carla.Map("Town04_Opt", Path(sources["Town04_OpenDRIVE"]["path"]).read_text(
        encoding="utf-8"))
    reference = {}
    for frame, semantic_frame in zip(capture["rows"], semantic["rows"]):
        sample = frame["sample_id"]
        if sample != semantic_frame["sample_id"]:
            raise RuntimeError("Town04 semantic registration mismatch")
        mask_name = sample + "_roadline_mask.png"
        tags_name = sample + "_semantic_tags.png"
        mask_path = capture_path.parent / mask_name
        tags_path = semantic_path.parent / tags_name
        if (sha(mask_path) != frame["files"][mask_name]
                or sha(mask_path) != sha(semantic_path.parent / mask_name)
                or sha(tags_path) != semantic_frame["files"][tags_name]):
            raise RuntimeError("Town04 mask/tag hash mismatch")
        mask = np.asarray(Image.open(mask_path).convert("L")) == 255
        assigned = _masks(carla, road_map, capture, frame, mask,
                          component=component_summary["parameters"])
        reference[sample] = {"left": assigned["left_mask"],
                             "right": assigned["right_mask"],
                             "tags": np.asarray(Image.open(tags_path), dtype=np.uint8),
                             "ready": assigned["left_pixels"] > 0 and assigned["right_pixels"] > 0,
                             "mask_sha256": sha(mask_path), "tags_sha256": sha(tags_path)}
    rows = []
    combinations = []
    for combo in inference["combinations"]:
        condition, variant = combo["condition"], combo["variant"]
        if condition not in CONDITIONS or variant not in ("contrast8", "contrast12", "contrast16"):
            raise RuntimeError("W1 condition/variant outside protocol")
        directory = inference_path.parent / condition / variant
        paths = sorted(directory.glob("*.json"))
        listing = hashlib.sha256("".join(p.name + ":" + sha(p) + "\n" for p in paths).encode()).hexdigest()
        if len(paths) != 30 or listing != combo["prediction_listing_sha256"]:
            raise RuntimeError("W1 prediction coverage/listing mismatch")
        group = []
        for frame in capture["rows"]:
            sample = frame["sample_id"]
            pred_path = directory / (sample + ".json")
            pred = json.loads(pred_path.read_text(encoding="utf-8"))
            rgb_path = capture_path.parent / (sample + "_rgb.png")
            rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
            transformed = rgb if condition == "ClearNoon_original" else apply_transform(rgb, condition)
            if (pred["condition"] != condition or pred["variant"] != variant
                    or pred["timestamp_ns"] != frame["timestamp_ns"]
                    or pred["source_rgb_sha256"] != sha(rgb_path)
                    or pred["transformed_rgb_raw_sha256"] != hashlib.sha256(
                        transformed.tobytes()).hexdigest()
                    or pred["warning_enabled"] is not False):
                raise RuntimeError("W1 prediction identity/RGB mismatch")
            ref = reference[sample]
            methods = assess_methods(pred["candidates"],
                                     {"no_pruning": pred["no_pruning_indices"],
                                      "s0b": pred["context_selected_indices"]},
                                     ref["left"], ref["right"], thresholds=thresholds)
            group.append({"condition": condition, "variant": variant, "sample_id": sample,
                          "frame_index": frame["frame_index"], "reference_ready": ref["ready"],
                          "candidate_count": pred["candidate_count"],
                          "prediction_sha256": sha(pred_path),
                          "source_rgb_sha256": sha(rgb_path),
                          "roadline_mask_sha256": ref["mask_sha256"],
                          "semantic_tags_sha256": ref["tags_sha256"],
                          "candidate_votes": [vote_tags(ref["tags"], c["pixel_points"])
                                              for c in pred["candidates"]],
                          "methods": methods})
        if [r["frame_index"] for r in group] != list(range(30)):
            raise RuntimeError("W1 frame order mismatch")
        combinations.append({"condition": condition, "variant": variant,
                             "frame_count": 30,
                             "reference_ready_frames": sum(r["reference_ready"] for r in group),
                             "zero_proposal_frames": sum(r["candidate_count"] == 0 for r in group),
                             "methods": {name: summarize_condition_rows(group, name)
                                         for name in ("no_pruning", "s0b")}})
        rows.extend(group)
    if len(rows) != 360:
        raise RuntimeError("W1 evaluation total mismatch")
    output_dir.mkdir(parents=True)
    records_path = output_dir / "eval_records.jsonl"
    with records_path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    summary = {"schema": "quan-w1-local-contrast-development-eval-v1",
               "status": "DEVELOPMENT_DIAGNOSTIC_ONLY",
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "claim_scope": "previously seen Town04 development; not independent confirmation",
               "record_total": len(rows), "combinations": combinations,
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
    print(json.dumps({"status": result["status"], "record_total": result["record_total"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
