"""Evaluator-only CARLA semantic diagnostic of sealed Town05 RGB predictions."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.audit_quan_semantic_proposals import TAG_SOURCE, vote_tags
from scripts.validate_quan_carla_roadline_dynamic import sha


def summarize_rows(rows: list[dict]) -> dict:
    summary = {}
    for name, key in (("no_pruning", "no_pruning_indices"),
                      ("baseline", "baseline_selected_indices"),
                      ("context", "context_selected_indices")):
        counts = Counter({"RoadLine": 0, "Terrain": 0,
                          "GuardRail": 0, "Vegetation": 0})
        frames_with_two = 0
        frames_with_one = 0
        frames_with_none = 0
        for row in rows:
            indices = row[key]
            if len(indices) >= 2:
                frames_with_two += 1
            elif len(indices) == 1:
                frames_with_one += 1
            else:
                frames_with_none += 1
            for index in indices:
                counts[row["votes"][index]["dominant_name"]] += 1
        summary[name] = {**dict(counts),
                         "frames_with_two_candidates": frames_with_two,
                         "frames_with_one_candidate": frames_with_one,
                         "frames_with_no_candidate": frames_with_none,
                         "candidate_total": sum(counts.values())}
    return summary


def evaluate(protocol_path: Path, capture_path: Path, inference_path: Path,
             output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    inference = json.loads(inference_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-lane-s4-unseen-protocol-v1"
            or capture.get("map") != "Carla/Maps/Town05_Opt"
            or capture.get("frame_count") != 30
            or capture.get("full_semantic_tags_evaluator_only") is not True
            or inference.get("schema") != "quan-s4-unseen-rgb-inference-manifest-v1"
            or inference.get("status") != "PREDICTION_COMPLETE"
            or inference.get("protocol_sha256") != sha(protocol_path)
            or inference.get("capture_sha256") != sha(capture_path)
            or inference.get("frame_count") != 30
            or inference.get("warning_enabled") is not False):
        raise RuntimeError("unseen evaluator source binding mismatch")
    pred_dir = inference_path.parent / "predictions"
    paths = sorted(pred_dir.glob("*.json"))
    if len(paths) != 30:
        raise RuntimeError("unseen prediction coverage mismatch")
    listing = hashlib.sha256("".join(
        path.name + ":" + sha(path) + "\n" for path in paths
    ).encode()).hexdigest()
    if listing != inference["prediction_listing_sha256"]:
        raise RuntimeError("unseen prediction listing hash mismatch")
    rows = []
    for capture_row in capture["rows"]:
        sample = capture_row["sample_id"]
        path = pred_dir / (sample + ".json")
        record = json.loads(path.read_text(encoding="utf-8"))
        tags_name = sample + "_semantic_tags.png"
        tags_path = capture_path.parent / tags_name
        rgb_name = sample + "_rgb.png"
        if (sha(tags_path) != capture_row["files"][tags_name]
                or sha(capture_path.parent / rgb_name) != capture_row["files"][rgb_name]
                or record["sample_id"] != sample
                or record["frame_index"] != capture_row["frame_index"]
                or record["timestamp_ns"] != capture_row["timestamp_ns"]
                or record["image_sha256"] != capture_row["files"][rgb_name]
                or record["warning_enabled"] is not False):
            raise RuntimeError(f"unseen frame/hash mismatch: {sample}")
        tags = np.array(Image.open(tags_path), dtype=np.uint8)
        if tags.shape != (capture["camera"]["height"], capture["camera"]["width"]):
            raise RuntimeError("unseen semantic tag shape mismatch")
        votes = [vote_tags(tags, candidate["pixel_points"])
                 for candidate in record["candidates"]]
        for key in ("no_pruning_indices", "baseline_selected_indices",
                    "context_selected_indices"):
            indices = record[key]
            if (len(indices) != len(set(indices))
                    or any(not isinstance(index, int) or index < 0
                           or index >= len(votes) for index in indices)):
                raise RuntimeError("invalid unseen candidate indices")
        rows.append({"sample_id": sample, "frame_index": capture_row["frame_index"],
                     "rgb_sha256": record["image_sha256"],
                     "semantic_tags_sha256": sha(tags_path),
                     "candidate_anchors_px": [candidate["anchor_x_px"]
                                              for candidate in record["candidates"]],
                     "votes": votes,
                     "no_pruning_indices": record["no_pruning_indices"],
                     "baseline_selected_indices": record["baseline_selected_indices"],
                     "context_selected_indices": record["context_selected_indices"]})
    if [row["frame_index"] for row in rows] != list(range(30)):
        raise RuntimeError("unseen frame order mismatch")
    output_dir.mkdir(parents=True)
    records_path = output_dir / "scene_class_records.jsonl"
    with records_path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    summary = {"schema": "quan-s4-unseen-scene-class-diagnostic-v1",
               "status": "SIMULATOR_DIAGNOSTIC_ONLY",
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "map": capture["map"], "route": capture["route"],
               "frame_count": len(rows), "method_summaries": summarize_rows(rows),
               "tag_source": TAG_SOURCE,
               "claim_scope": "CARLA full-semantic scene class at RGB candidate points; no real-road, physical or legal GT",
               "side_match_status": "NOT_EVALUATED_NO_UNSEEN_INDEPENDENT_EGO_SIDE_REFERENCE",
               "records_path": str(records_path), "records_sha256": sha(records_path),
               "protocol_sha256": sha(protocol_path), "capture_sha256": sha(capture_path),
               "inference_sha256": sha(inference_path),
               "script_sha256": sha(Path(__file__)),
               "predictor_used_semantic_tags": False, "warning_enabled": False}
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "capture", "inference", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.protocol, args.capture, args.inference, args.output_dir)
    print(json.dumps({"status": result["status"],
                      "method_summaries": result["method_summaries"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
