"""Validation-only upper bound of Z decoder on perfect CARLA RoadLine masks."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.evaluate_quan_town05_ego_side import assess_methods
from scripts.quan_z_roadline_decoder_v2 import decode_proposals, select_nearest_center
from scripts.validate_quan_carla_roadline_dynamic import sha


def audit(dataset_path: Path, q0_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("decoder oracle artifact exists")
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    q0 = json.loads(q0_path.read_text(encoding="utf-8"))
    if (dataset.get("status") != "FROZEN_FOR_TRAINING"
            or dataset.get("counts", {}).get("validation") != 120):
        raise RuntimeError("Z decoder oracle dataset mismatch")
    thresholds = {key: q0["metric"][key] for key in (
        "row_distance_px_max", "min_visible_overlap_rows", "min_paint_row_recall",
        "min_conditional_alignment")}
    rows = []
    for record in dataset["records"]:
        if record["split"] != "validation":
            continue
        mask_path = Path(record["mask_path"])
        if sha(mask_path) != record["mask_sha256"]:
            raise RuntimeError("decoder oracle mask hash mismatch")
        binary = np.asarray(Image.open(mask_path).convert("L"), dtype=np.float32) / 255
        side_masks = {}
        for side, item in record["evaluator_only_side_masks"].items():
            path = Path(item["path"])
            if sha(path) != item["sha256"]:
                raise RuntimeError("decoder oracle side mask hash mismatch")
            side_masks[side] = np.asarray(Image.open(path).convert("L")) == 255
        candidates = decode_proposals(binary)
        selected = select_nearest_center(candidates)
        methods = assess_methods(candidates, {
            "all_decoded": list(range(len(candidates))), "nearest_center": selected},
            side_masks["left"], side_masks["right"], thresholds=thresholds)
        rows.append({"id": record["id"], "map": record["map"],
                     "road_id": record["road_id"], "side": record["side"],
                     "frame_index": record["frame_index"],
                     "candidate_count": len(candidates), "methods": methods})
    if len(rows) != 120:
        raise RuntimeError("decoder oracle validation coverage mismatch")
    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['map']}_road{row['road_id']}_{row['side']}"].append(row)
    summaries = {}
    for name, frames in groups.items():
        summaries[name] = {}
        for method in ("all_decoded", "nearest_center"):
            summaries[name][method] = {
                "two_side_frames": sum(len(row["methods"][method]["matched_sides"]) == 2
                                       for row in frames),
                "left_match_frames": sum("left" in row["methods"][method]["matched_sides"]
                                         for row in frames),
                "right_match_frames": sum("right" in row["methods"][method]["matched_sides"]
                                          for row in frames),
                "unknown_candidates": sum(row["methods"][method]["unknown_candidate_count"]
                                          for row in frames),
                "shifted_match_total": sum(row["methods"][method]["shifted_match_count"]
                                           for row in frames)}
    report = {"schema": "quan-z2-decoder-perfect-mask-oracle-v1",
              "status": "VALIDATION_ORACLE_DIAGNOSTIC_ONLY",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "dataset_sha256": sha(dataset_path), "q0_sha256": sha(q0_path),
              "script_sha256": sha(Path(__file__)),
              "decoder_sha256": sha(Path(__file__).with_name(
                  "quan_z_roadline_decoder_v2.py")),
              "record_count": len(rows), "summaries": summaries,
              "rows": rows, "predictor_inputs": ["perfect CARLA mask oracle, not RGB"],
              "claim_scope": "decoder feasibility only; not model accuracy",
              "warning_enabled": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--q0", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.dataset, args.q0, args.output)
    print(json.dumps({key: {method: value["two_side_frames"] for method, value in row.items()}
                      for key, row in result["summaries"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
