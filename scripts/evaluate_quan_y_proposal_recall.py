"""Evaluator-only audit of frozen Y1 ONNX proposals against CARLA visible paint."""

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
from scripts.evaluate_quan_rgb_stress import _masks, summarize_condition_rows
from scripts.evaluate_quan_town05_ego_side import assess_methods
from scripts.validate_quan_carla_roadline_dynamic import sha


MODELS = ("clrnet", "ufld", "laneatt")
SOURCES = ("Town04_road5", "Town05_road19")


def _verified(path: Path, expected: str) -> dict:
    actual = sha(path)
    if actual != expected:
        raise RuntimeError(f"source hash mismatch: {path}")
    return {"path": str(path), "sha256": actual}


def _prediction_paths(directory: Path, capture: dict, listing_sha: str) -> list[Path]:
    expected = {row["sample_id"] + ".json" for row in capture["rows"]}
    paths = sorted(p for p in directory.glob("*.json") if p.name in expected)
    if len(paths) != 30 or {p.name for p in paths} != expected:
        raise RuntimeError("Y1 prediction coverage mismatch")
    listing = hashlib.sha256("".join(p.name + ":" + sha(p) + "\n"
                                     for p in paths).encode()).hexdigest()
    if listing != listing_sha:
        raise RuntimeError("Y1 prediction listing hash mismatch")
    return paths


def make_lock(protocol_path: Path, x2_lock_path: Path, x3_lock_path: Path,
              inference_paths: dict[str, dict[str, Path]], output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("source lock already exists")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("schema") != "quan-y0-proposal-recall-protocol-v1":
        raise RuntimeError("Y0 protocol mismatch")
    x2 = json.loads(x2_lock_path.read_text(encoding="utf-8"))["sources"]
    x3 = json.loads(x3_lock_path.read_text(encoding="utf-8"))["sources"]
    files = {"protocol": {"path": str(protocol_path), "sha256": sha(protocol_path)}}
    for key in ("q0", "q0_components", "Town04_OpenDRIVE", "carla_wheel"):
        item = x2[key]
        files[key] = _verified(Path(item["path"]), item["sha256"])
    files["Town05_OpenDRIVE"] = _verified(
        Path(x3["Town05_OpenDRIVE"]["path"]), x3["Town05_OpenDRIVE"]["sha256"])
    inputs = {}
    for source in SOURCES:
        spec = protocol["development_sources"][source]
        capture_path = Path(spec["capture"]["path"])
        semantic_path = Path(spec["semantic"]["path"])
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
        inputs[source] = {"capture": _verified(capture_path, spec["capture"]["sha256"]),
                          "semantic": _verified(semantic_path, spec["semantic"]["sha256"]),
                          "models": {}}
        for model in MODELS:
            path = inference_paths[source][model]
            report = json.loads(path.read_text(encoding="utf-8"))
            if (report.get("status") != "DEVELOPMENT_PREDICTION_COMPLETE"
                    or report.get("source") != source or report.get("model") != model
                    or report.get("record_total") != 30
                    or report.get("protocol_sha256") != files["protocol"]["sha256"]
                    or report.get("capture_sha256") != inputs[source]["capture"]["sha256"]
                    or report.get("invalid_frame_indices") != []):
                raise RuntimeError(f"Y1 inference report mismatch: {source}/{model}")
            _prediction_paths(path.parent, capture, report["prediction_listing_sha256"])
            inputs[source]["models"][model] = {"manifest": {"path": str(path),
                                                               "sha256": sha(path)},
                                                 "listing_sha256": report["prediction_listing_sha256"]}
    lock = {"schema": "quan-y2-evaluator-source-lock-v1",
            "status": "LOCKED_BEFORE_SCORING",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "files": files, "development": inputs,
            "evaluator_only": True, "warning_enabled": False,
            "claim_scope": "CARLA previously-seen development diagnostic only"}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(lock, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return lock


def evaluate(lock_path: Path, output_dir: Path) -> dict:
    import carla

    if output_dir.exists():
        raise RuntimeError("output directory exists")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if (lock.get("schema") != "quan-y2-evaluator-source-lock-v1"
            or lock.get("status") != "LOCKED_BEFORE_SCORING"
            or lock.get("evaluator_only") is not True
            or lock.get("warning_enabled") is not False):
        raise RuntimeError("Y2 source lock mismatch")
    files = lock["files"]
    for item in files.values():
        _verified(Path(item["path"]), item["sha256"])
    protocol = json.loads(Path(files["protocol"]["path"]).read_text(encoding="utf-8"))
    q0 = json.loads(Path(files["q0"]["path"]).read_text(encoding="utf-8"))
    component = json.loads(Path(files["q0_components"]["path"]).read_text(
        encoding="utf-8"))["parameters"]
    thresholds = {key: q0["metric"][key] for key in (
        "row_distance_px_max", "min_visible_overlap_rows", "min_paint_row_recall",
        "min_conditional_alignment")}
    rows = []
    for source in SOURCES:
        entry = lock["development"][source]
        for item in (entry["capture"], entry["semantic"]):
            _verified(Path(item["path"]), item["sha256"])
        capture_path = Path(entry["capture"]["path"])
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
        semantic_path = Path(entry["semantic"]["path"])
        semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
        spec = protocol["development_sources"][source]
        if (capture.get("status") != "CAPTURE_COMPLETE" or capture.get("frame_count") != 30
                or capture.get("map") != "Carla/Maps/" + spec["map"]
                or capture["route"]["road_id"] != spec["road_id"]
                or len(semantic["rows"]) != 30):
            raise RuntimeError(f"Y2 capture scope mismatch: {source}")
        road_map = carla.Map(spec["map"], Path(files[spec["map"].split("_")[0]
                                               + "_OpenDRIVE"]["path"]).read_text(
                                                   encoding="utf-8"))
        model_paths = {}
        for model in MODELS:
            item = entry["models"][model]
            manifest_path = Path(item["manifest"]["path"])
            _verified(manifest_path, item["manifest"]["sha256"])
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            model_paths[model] = {p.stem: p for p in _prediction_paths(
                manifest_path.parent, capture, item["listing_sha256"])}
        for frame, sem_frame in zip(capture["rows"], semantic["rows"]):
            sample = frame["sample_id"]
            if sem_frame["sample_id"] != sample:
                raise RuntimeError("Y2 semantic registration mismatch")
            rgb = capture_path.parent / (sample + "_rgb.png")
            mask_path = capture_path.parent / (sample + "_roadline_mask.png")
            sem_mask = semantic_path.parent / (sample + "_roadline_mask.png")
            tags_path = semantic_path.parent / (sample + "_semantic_tags.png")
            for path, expected in ((rgb, frame["files"][rgb.name]),
                                   (mask_path, frame["files"][mask_path.name]),
                                   (tags_path, sem_frame["files"][tags_path.name])):
                _verified(path, expected)
            if sha(mask_path) != sha(sem_mask):
                raise RuntimeError("Y2 semantic mask mismatch")
            mask = np.asarray(Image.open(mask_path).convert("L")) == 255
            tags = np.asarray(Image.open(tags_path), dtype=np.uint8)
            assigned = _masks(carla, road_map, capture, frame, mask, component=component)
            per_model = {}
            for model in MODELS:
                pred_path = model_paths[model][sample]
                pred = json.loads(pred_path.read_text(encoding="utf-8"))
                if (pred.get("sample_id") != sample
                        or pred.get("timestamp_ns") != frame["timestamp_ns"]
                        or pred.get("source_rgb_sha256") != sha(rgb)
                        or pred.get("coordinate_status") != "VALID"
                        or pred.get("invalid_lanes") != []
                        or pred.get("warning_enabled") is not False):
                    raise RuntimeError(f"Y2 prediction binding mismatch: {source}/{model}/{sample}")
                candidates = pred["candidates"]
                if pred["candidate_count"] != len(candidates):
                    raise RuntimeError("Y2 candidate count mismatch")
                method = assess_methods(candidates, {"all_decoded": list(range(len(candidates)))},
                                        assigned["left_mask"], assigned["right_mask"],
                                        thresholds=thresholds)["all_decoded"]
                per_model[model] = {"prediction_sha256": sha(pred_path),
                                    "candidate_count": len(candidates),
                                    "candidate_votes": [vote_tags(tags, c["pixel_points"])
                                                        for c in candidates],
                                    "method": method}
            rows.append({"source": source, "sample_id": sample,
                         "frame_index": frame["frame_index"],
                         "timestamp_ns": frame["timestamp_ns"],
                         "reference_ready": assigned["left_pixels"] > 0
                         and assigned["right_pixels"] > 0,
                         "paint_pixels": {s: assigned[s + "_pixels"]
                                          for s in ("left", "right", "unknown")},
                         "rgb_sha256": sha(rgb), "mask_sha256": sha(mask_path),
                         "tags_sha256": sha(tags_path), "models": per_model})
    if len(rows) != 60:
        raise RuntimeError("Y2 frame coverage mismatch")
    summaries = {}
    for source in SOURCES:
        subset = [r for r in rows if r["source"] == source]
        summaries[source] = {"reference_ready_frames": sum(r["reference_ready"] for r in subset),
                             "models": {}}
        for model in MODELS:
            shaped = [{"methods": {"all_decoded": r["models"][model]["method"]},
                       "candidate_votes": r["models"][model]["candidate_votes"]}
                      for r in subset]
            metrics = summarize_condition_rows(shaped, "all_decoded")
            metrics["empty_lane_frames"] = sum(r["models"][model]["candidate_count"] == 0
                                               for r in subset)
            summaries[source]["models"][model] = metrics
    output_dir.mkdir(parents=True)
    records = output_dir / "eval_records.jsonl"
    with records.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    gate = protocol["development_candidate_gate"]
    eligibility = {model: all(
        summaries[source]["reference_ready_frames"] == gate["reference_ready_required_each"]
        and summaries[source]["models"][model]["two_matched_side_frames"]
            >= gate["min_two_side_frames_each_episode"]
        for source in SOURCES)
        and sum(summaries[source]["models"][model]["shifted_match_total"]
                for source in SOURCES) <= gate["shifted_match_total_max"]
        for model in MODELS}
    report = {"schema": "quan-y2-frozen-proposal-recall-v1",
              "status": "DEVELOPMENT_DIAGNOSTIC_ONLY",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "source_lock_sha256": sha(lock_path), "script_sha256": sha(Path(__file__)),
              "records_path": str(records), "records_sha256": sha(records),
              "frame_count": len(rows), "summaries": summaries,
              "development_eligibility": eligibility,
              "warning_enabled": False, "physical_ground_truth": False,
              "claim_scope": "CARLA map/semantic evaluator-only; not road/legal/physical accuracy"}
    with (output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    lock = sub.add_parser("lock")
    lock.add_argument("--protocol", type=Path, required=True)
    lock.add_argument("--x2-lock", type=Path, required=True)
    lock.add_argument("--x3-lock", type=Path, required=True)
    lock.add_argument("--inference-root", type=Path, required=True)
    lock.add_argument("--output", type=Path, required=True)
    score = sub.add_parser("score")
    score.add_argument("--lock", type=Path, required=True)
    score.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "lock":
        paths = {source: {model: args.inference_root /
                 ("y1_town04_clrnet_20261001_0620" if source == "Town04_road5"
                  and model == "clrnet" else f"y1_{source}_{model}_20261001_0621") /
                 "inference_manifest.json" for model in MODELS} for source in SOURCES}
        result = make_lock(args.protocol, args.x2_lock, args.x3_lock, paths, args.output)
        print(json.dumps({"status": result["status"], "sha256": sha(args.output)}))
    else:
        result = evaluate(args.lock, args.output_dir)
        print(json.dumps({"status": result["status"], "eligibility":
                          result["development_eligibility"], "summary":
                          str(args.output_dir / "summary.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
