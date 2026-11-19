"""Validation-only selection of Z2 checkpoint and binary-mask threshold."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch

from scripts.export_quan_lane_onnx import linux_path
from scripts.evaluate_quan_town05_ego_side import assess_methods
from scripts.quan_z_roadline_decoder_v2 import decode_proposals
from scripts.quan_z_roadline_model import SmallUNet
from scripts.validate_quan_carla_roadline_dynamic import sha


def _load_validation(dataset: dict) -> list[dict]:
    prepared = []
    for record in dataset["records"]:
        if record["split"] != "validation":
            continue
        rgb_path = linux_path(record["rgb_path"])
        if sha(rgb_path) != record["rgb_sha256"]:
            raise RuntimeError("Z2 validation RGB hash mismatch")
        bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (590, 1640):
            raise RuntimeError("Z2 validation RGB shape mismatch")
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (800, 288),
                         interpolation=cv2.INTER_AREA)
        sides = {}
        for side, item in record["evaluator_only_side_masks"].items():
            path = linux_path(item["path"])
            if sha(path) != item["sha256"]:
                raise RuntimeError("Z2 validation side-mask hash mismatch")
            sides[side] = np.asarray(Image.open(path).convert("L")) == 255
        prepared.append({"record": record, "rgb": rgb, "sides": sides})
    if len(prepared) != 120:
        raise RuntimeError("Z2 validation frame coverage mismatch")
    return prepared


def _score_frame(probability: np.ndarray, item: dict, threshold: float,
                 metric_thresholds: dict) -> dict:
    candidates = decode_proposals(probability, threshold=threshold)
    result = assess_methods(candidates, {"all_decoded": list(range(len(candidates)))},
                            item["sides"]["left"], item["sides"]["right"],
                            thresholds=metric_thresholds)["all_decoded"]
    record = item["record"]
    return {"id": record["id"], "map": record["map"],
            "road_id": record["road_id"], "side": record["side"],
            "frame_index": record["frame_index"],
            "matched_sides": result["matched_sides"],
            "candidate_count": len(candidates),
            "unknown_candidate_count": result["unknown_candidate_count"],
            "shifted_match_count": result["shifted_match_count"]}


def _summarize(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        key = f"{row['map']}_road{row['road_id']}_{row['side']}"
        groups[key].append(row)
    if len(groups) != 4 or any(len(group) != 30 for group in groups.values()):
        raise RuntimeError("Z2 validation episode coverage mismatch")
    episodes = {}
    for name, group in groups.items():
        episodes[name] = {
            "two_side_frames": sum(len(r["matched_sides"]) == 2 for r in group),
            "left_match_frames": sum("left" in r["matched_sides"] for r in group),
            "right_match_frames": sum("right" in r["matched_sides"] for r in group),
            "unknown_candidates": sum(r["unknown_candidate_count"] for r in group),
            "shifted_match_total": sum(r["shifted_match_count"] for r in group)}
    return {"episodes": episodes,
            "min_two_side_frames": min(x["two_side_frames"] for x in episodes.values()),
            "total_two_side_frames": sum(x["two_side_frames"] for x in episodes.values()),
            "unknown_candidates_total": sum(x["unknown_candidates"] for x in episodes.values()),
            "shifted_match_total": sum(x["shifted_match_total"] for x in episodes.values())}


def score(lock_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("Z2 validation output exists")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if (lock.get("schema") != "quan-z2-validation-selection-lock-v1"
            or lock.get("status") != "LOCKED_BEFORE_CHECKPOINT_SCORING"
            or lock.get("candidate_count") != 60
            or lock.get("thresholds") != [0.3, 0.5, 0.7]
            or lock.get("primary_method") != "all_decoded"
            or not torch.cuda.is_available()):
        raise RuntimeError("Z2 validation lock/GPU mismatch")
    for item in lock["sources"].values():
        if sha(linux_path(item["path"])) != item["sha256"]:
            raise RuntimeError("Z2 validation source hash mismatch")
    dataset = json.loads(linux_path(lock["sources"]["dataset"]["path"]).read_text(
        encoding="utf-8"))
    y_lock = json.loads(linux_path(lock["sources"]["y_lock"]["path"]).read_text(
        encoding="utf-8"))
    q0_item = y_lock["files"]["q0"]
    if sha(linux_path(q0_item["path"])) != q0_item["sha256"]:
        raise RuntimeError("Z2 Q0 hash mismatch")
    q0 = json.loads(linux_path(q0_item["path"]).read_text(encoding="utf-8"))
    thresholds = {key: q0["metric"][key] for key in (
        "row_distance_px_max", "min_visible_overlap_rows", "min_paint_row_recall",
        "min_conditional_alignment")}
    frames = _load_validation(dataset)
    model = SmallUNet().cuda().eval()
    started = time.monotonic()
    combos = []
    for checkpoint in lock["checkpoints"]:
        path = linux_path(checkpoint["path"])
        if sha(path) != checkpoint["sha256"]:
            raise RuntimeError("Z2 checkpoint hash drift")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["epoch"] != checkpoint["epoch"] or state["seed"] != 17:
            raise RuntimeError("Z2 checkpoint metadata mismatch")
        model.load_state_dict(state["model"], strict=True)
        model.eval()
        rows_by_threshold = {threshold: [] for threshold in lock["thresholds"]}
        with torch.no_grad():
            for start in range(0, len(frames), 8):
                batch = frames[start:start+8]
                array = np.stack([item["rgb"].transpose(2, 0, 1)
                                  for item in batch]).astype(np.float32) / 255
                tensor = torch.from_numpy(array).cuda()
                probs = torch.sigmoid(model(tensor)).cpu().numpy()[:, 0]
                for probability, item in zip(probs, batch):
                    for threshold in lock["thresholds"]:
                        rows_by_threshold[threshold].append(_score_frame(
                            probability, item, threshold, thresholds))
        for threshold, rows in rows_by_threshold.items():
            metrics = _summarize(rows)
            combos.append({"epoch": checkpoint["epoch"],
                           "checkpoint_sha256": checkpoint["sha256"],
                           "threshold": threshold, **metrics})
        print(json.dumps({"epoch": checkpoint["epoch"], "summaries": [
            {"threshold": c["threshold"], "min_two_side": c["min_two_side_frames"],
             "total_two_side": c["total_two_side_frames"]}
            for c in combos[-3:]]}), flush=True)
    if len(combos) != 60:
        raise RuntimeError("Z2 validation combination coverage mismatch")
    best = max(combos, key=lambda c: (
        c["min_two_side_frames"], c["total_two_side_frames"],
        -c["unknown_candidates_total"], -c["shifted_match_total"],
        -c["epoch"], -c["threshold"]))
    output_dir.mkdir(parents=True)
    report = {"schema": "quan-z2-validation-selection-v1",
              "status": "VALIDATION_SELECTED_CHECKPOINT_FROZEN",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "lock_sha256": sha(lock_path), "script_sha256": sha(Path(__file__)),
              "decoder_sha256": lock["sources"]["decoder"]["sha256"],
              "validation_frame_count": len(frames),
              "combination_count": len(combos), "combinations": combos,
              "selection": best, "checkpoint_frozen": True,
              "elapsed_seconds": time.monotonic()-started,
              "predictor_inputs": ["RGB"], "evaluator_only_inputs": ["side masks"],
              "claim_scope": "CARLA route-separated validation only",
              "warning_enabled": False}
    with (output_dir / "selection.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.lock, args.output_dir)
    print(json.dumps({"status": result["status"], "selection": result["selection"],
                      "elapsed_seconds": result["elapsed_seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
