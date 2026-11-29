"""Evaluator-only AD audit of frozen AC side-logit visible support."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.lock_quan_z2_validation import local_path
from scripts.validate_quan_carla_roadline_dynamic import sha


def audit(probability_path: Path, reference_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("AD support audit exists")
    probability = json.loads(probability_path.read_text(encoding="utf-8"))
    references = json.loads(reference_path.read_text(encoding="utf-8"))
    if (probability.get("schema") != "quan-ad0-frozen-side-probabilities-v1"
            or probability.get("status") != "PROBABILITY_COMPLETE"
            or probability.get("record_count") != 60
            or references.get("status") != "EVALUATOR_ONLY_REFERENCE_READY"
            or references.get("record_count") != 60):
        raise RuntimeError("AD support source mismatch")
    ref_map = {(r["route"], r["sample_id"]): r for r in references["records"]}
    if len(ref_map) != 60:
        raise RuntimeError("AD duplicate evaluator identities")
    rows = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    for item in probability["rows"]:
        ref = ref_map[(item["route"], item["sample_id"])]
        if (item["rgb_sha256"] != ref["rgb_sha256"]
                or item["timestamp_ns"] != ref["timestamp_ns"]
                or item["frame_index"] != ref["frame_index"]):
            raise RuntimeError("AD probability/reference registration mismatch")
        path = local_path(item["probability_path"])
        if sha(path) != item["probability_sha256"]:
            raise RuntimeError("AD probability hash drift")
        prob = np.load(path, allow_pickle=False).astype(np.float32)
        if (prob.shape != (3, 288, 800) or not np.isfinite(prob).all()
                or np.min(prob) < 0 or np.max(prob) > 1):
            raise RuntimeError("AD probability contract mismatch")
        side_rows = {}
        for side, channel in (("left", 1), ("right", 2)):
            source = ref["side_masks"][side]
            mask_path = local_path(source["path"])
            if sha(mask_path) != source["sha256"]:
                raise RuntimeError("AD side mask hash drift")
            truth = np.asarray(Image.open(mask_path).convert("L")) == 255
            predicted = cv2.resize(prob[channel], (1640, 590),
                                   interpolation=cv2.INTER_LINEAR) >= 0.5
            near = cv2.dilate(truth.astype(np.uint8), kernel) > 0
            truth_rows = np.any(truth, axis=1)
            observed_rows = np.any(predicted & near, axis=1)
            side_rows[side] = {
                "truth_visible_rows": int(truth_rows.sum()),
                "observed_near_truth_rows": int((truth_rows & observed_rows).sum()),
                "row_recall_at_20px": (float((truth_rows & observed_rows).sum()/truth_rows.sum())
                                       if truth_rows.any() else None),
                "predicted_pixels": int(predicted.sum()),
                "near_truth_pixels": int((predicted & near).sum()),
                "far_from_truth_pixels": int((predicted & ~near).sum())}
        rows.append({"route": item["route"], "sample_id": item["sample_id"],
                     "frame_index": item["frame_index"],
                     "probability_sha256": item["probability_sha256"],
                     "sides": side_rows})
    groups = defaultdict(list)
    for row in rows:
        groups[row["route"]].append(row)
    summaries = {}
    for route, group in groups.items():
        if len(group) != 30:
            raise RuntimeError("AD route coverage mismatch")
        summaries[route] = {
            side: {
                "median_truth_visible_rows": float(np.median(
                    [r["sides"][side]["truth_visible_rows"] for r in group])),
                "median_row_recall_at_20px": float(np.median(
                    [r["sides"][side]["row_recall_at_20px"] for r in group])),
                "frames_recall_ge_0_5": sum(
                    r["sides"][side]["row_recall_at_20px"] >= 0.5 for r in group),
                "median_far_predicted_pixels": float(np.median(
                    [r["sides"][side]["far_from_truth_pixels"] for r in group]))}
            for side in ("left", "right")}
    result = {"schema": "quan-ad0-side-support-audit-v1",
              "status": "EVALUATOR_ONLY_DIAGNOSTIC",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "probability_manifest_sha256": sha(probability_path),
              "reference_manifest_sha256": sha(reference_path),
              "script_sha256": sha(Path(__file__)),
              "record_count": len(rows), "summaries": summaries, "rows": rows,
              "tolerance_px": 20,
              "predictor_oracle_access_allowed": False,
              "claim_scope": "CARLA evaluator-only side-logit support diagnostic",
              "warning_enabled": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probability", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.probability, args.reference, args.output)
    print(json.dumps({"status": result["status"], "summaries": result["summaries"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
