"""Evaluator-only ego-side audit for X frozen CLRNet role selection."""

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
from scripts.validate_quan_carla_roadline_dynamic import sha


def evaluate(lock_path: Path, output_dir: Path) -> dict:
    import carla

    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
    if (lock.get("schema") not in ("quan-x2-development-evaluator-lock-v1",
                                    "quan-x3-confirmation-evaluator-lock-v1")
            or lock.get("status") != "LOCKED_BEFORE_SCORING"
            or lock.get("evaluator_only") is not True
            or lock.get("warning_enabled") is not False):
        raise RuntimeError("X evaluator lock mismatch")
    sources = lock["sources"]
    for name, item in sources.items():
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"X evaluator source hash mismatch: {name}")
    protocol = json.loads(Path(sources["protocol"]["path"]).read_text(encoding="utf-8"))
    capture_path = Path(sources["capture"]["path"])
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    semantic_path = Path(sources["semantic"]["path"])
    semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
    model_path = Path(sources["model_inference"]["path"])
    model = json.loads(model_path.read_text(encoding="utf-8"))
    selector_path = Path(sources["selector_inference"]["path"])
    selector = json.loads(selector_path.read_text(encoding="utf-8"))
    development = capture.get("map") == "Carla/Maps/Town04_Opt"
    expected_variants = ({"nearest_center", "causal_nearest_center"} if development
                         else {"nearest_center", "causal_nearest_center"} & {
                             row["variant"] for row in selector["combinations"]})
    map_key = "Town04_OpenDRIVE" if development else "Town05_OpenDRIVE"
    if (model.get("model") != "clrnet" or capture.get("frame_count") != 30
            or model.get("capture_sha256") != sha(capture_path)
            or selector.get("capture_sha256") != sha(capture_path)
            or selector.get("model_inference_sha256") != sha(model_path)
            or selector.get("protocol_sha256") != sha(Path(sources["protocol"]["path"]))
            or {row["variant"] for row in selector["combinations"]} != expected_variants
            or map_key not in sources):
        raise RuntimeError("X model/selector/capture contract mismatch")
    if development:
        if (capture["route"]["road_id"] != 5
                or semantic_path == capture_path):
            raise RuntimeError("X Town04 development scope mismatch")
    else:
        plan = protocol["unseen_confirmation"]
        if (capture["route"]["road_id"] != plan["road_id"]
                or capture["seed"] != plan["seed"]
                or capture["weather"] != plan["weather"]
                or semantic_path != capture_path):
            raise RuntimeError("X Town05 confirmation scope mismatch")
    if len(capture["rows"]) != 30 or len(semantic["rows"]) != 30:
        raise RuntimeError("X reference coverage mismatch")
    q0 = json.loads(Path(sources["q0"]["path"]).read_text(encoding="utf-8"))
    component = json.loads(Path(sources["q0_components"]["path"]).read_text(
        encoding="utf-8"))["parameters"]
    thresholds = {key: q0["metric"][key] for key in (
        "row_distance_px_max", "min_visible_overlap_rows", "min_paint_row_recall",
        "min_conditional_alignment")}
    map_name = capture["map"].split("/")[-1]
    road_map = carla.Map(map_name, Path(sources[map_key]["path"]).read_text(
        encoding="utf-8"))
    for combo in selector["combinations"]:
        directory = selector_path.parent / combo["variant"]
        paths = sorted(directory.glob("*.json"))
        listing = hashlib.sha256("".join(p.name + ":" + sha(p) + "\n" for p in paths).encode()).hexdigest()
        if len(paths) != 30 or listing != combo["prediction_listing_sha256"]:
            raise RuntimeError("X selector listing mismatch")
    rows = []
    for frame, semantic_frame in zip(capture["rows"], semantic["rows"]):
        sample = frame["sample_id"]
        if sample != semantic_frame["sample_id"]:
            raise RuntimeError("X semantic frame registration mismatch")
        rgb_path = capture_path.parent / (sample + "_rgb.png")
        mask_path = capture_path.parent / (sample + "_roadline_mask.png")
        sem_mask_path = semantic_path.parent / (sample + "_roadline_mask.png")
        tags_path = semantic_path.parent / (sample + "_semantic_tags.png")
        if (sha(rgb_path) != frame["files"][rgb_path.name]
                or sha(mask_path) != frame["files"][mask_path.name]
                or sha(mask_path) != sha(sem_mask_path)
                or sha(tags_path) != semantic_frame["files"][tags_path.name]):
            raise RuntimeError("X RGB/mask/tag hash mismatch")
        mask = np.asarray(Image.open(mask_path).convert("L")) == 255
        tags = np.asarray(Image.open(tags_path), dtype=np.uint8)
        assigned = _masks(carla, road_map, capture, frame, mask, component=component)
        pred_path = model_path.parent / (sample + ".json")
        pred = json.loads(pred_path.read_text(encoding="utf-8"))
        if (pred["sample_id"] != sample or pred["source_rgb_sha256"] != sha(rgb_path)
                or pred["coordinates_status"] != "VALID" or pred["invalid_lanes"]
                or pred["timestamp_ns"] != frame["timestamp_ns"]):
            raise RuntimeError("X CLRNet prediction binding mismatch")
        selected = {"all_decoded": list(range(pred["candidate_count"]))}
        reason_codes = {}
        for variant in expected_variants:
            choice_path = selector_path.parent / variant / (sample + ".json")
            choice = json.loads(choice_path.read_text(encoding="utf-8"))
            if (choice["sample_id"] != sample or choice["model_prediction_sha256"] != sha(pred_path)
                    or choice["source_rgb_sha256"] != sha(rgb_path)
                    or choice["timestamp_ns"] != frame["timestamp_ns"]
                    or choice["warning_enabled"] is not False):
                raise RuntimeError("X selector prediction binding mismatch")
            selected[variant] = choice["selected_indices"]
            reason_codes[variant] = choice["reason_codes"]
        methods = assess_methods(pred["candidates"], selected,
                                 assigned["left_mask"], assigned["right_mask"],
                                 thresholds=thresholds)
        rows.append({"sample_id": sample, "frame_index": frame["frame_index"],
                     "timestamp_ns": frame["timestamp_ns"],
                     "reference_ready": assigned["left_pixels"] > 0 and assigned["right_pixels"] > 0,
                     "source_rgb_sha256": sha(rgb_path),
                     "roadline_mask_sha256": sha(mask_path),
                     "semantic_tags_sha256": sha(tags_path),
                     "model_prediction_sha256": sha(pred_path),
                     "candidate_count": pred["candidate_count"],
                     "candidate_votes": [vote_tags(tags, c["pixel_points"])
                                         for c in pred["candidates"]],
                     "selector_reason_codes": reason_codes,
                     "methods": methods})
    if [row["frame_index"] for row in rows] != list(range(30)):
        raise RuntimeError("X evaluator frame order mismatch")
    summary_methods = {name: summarize_condition_rows(rows, name)
                       for name in ("all_decoded", *sorted(expected_variants))}
    output_dir.mkdir(parents=True)
    records_path = output_dir / "eval_records.jsonl"
    with records_path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    report = {"schema": "quan-x-ego-selector-evaluation-v1",
              "status": "DEVELOPMENT_DIAGNOSTIC_ONLY" if development else
                        "CONFIRMATION_DIAGNOSTIC_ONLY",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "claim_scope": "previously seen Town04" if development else
                             "one Town05 road9 CARLA episode, no real-road GT",
              "frame_count": len(rows),
              "reference_ready_frames": sum(row["reference_ready"] for row in rows),
              "methods": summary_methods, "records_path": str(records_path),
              "records_sha256": sha(records_path),
              "source_lock_sha256": sha(lock_path), "script_sha256": sha(Path(__file__)),
              "predictor_used_oracle": False, "warning_enabled": False}
    (output_dir / "summary.json").write_text(json.dumps(
        report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.source_lock, args.output_dir)
    print(json.dumps({"status": result["status"], "methods": result["methods"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
