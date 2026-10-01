"""Score AA frozen probability decoder against evaluator-only CARLA side masks."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from scripts.evaluate_quan_town05_ego_side import assess_methods
from scripts.lock_quan_z2_validation import local_path
from scripts.quan_aa_graph_dash_decoder import decode_proposals as graph_decode
from scripts.quan_z_roadline_decoder_v2 import decode_proposals
from scripts.validate_quan_carla_roadline_dynamic import sha


def score(protocol_path: Path, probability_path: Path, reference_path: Path,
          y_lock_path: Path, output_dir: Path, *, method: str = "v2",
          max_gap_rows: int = 180, curvature_penalty: float = 0.5,
          spline_degree: int = 2) -> dict:
    if output_dir.exists():
        raise RuntimeError("AA decoder score output exists")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    probabilities = json.loads(probability_path.read_text(encoding="utf-8"))
    references = json.loads(reference_path.read_text(encoding="utf-8"))
    lock = json.loads(y_lock_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-aa0-curve-decoder-protocol-v1"
            or probabilities.get("status") != "PROBABILITY_COMPLETE"
            or probabilities.get("record_count") != 60
            or references.get("status") != "EVALUATOR_ONLY_REFERENCE_READY"
            or references.get("record_count") != 60
            or references.get("y_lock_sha256") != sha(y_lock_path)):
        raise RuntimeError("AA source status mismatch")
    for item in (*protocol["sources"].values(), *lock["files"].values()):
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError("AA source hash drift")
    q0_item = lock["files"]["q0"]
    q0 = json.loads(Path(q0_item["path"]).read_text(encoding="utf-8"))
    thresholds = {key: q0["metric"][key] for key in (
        "row_distance_px_max", "min_visible_overlap_rows", "min_paint_row_recall",
        "min_conditional_alignment")}
    refs = {(r["route"], r["sample_id"]): r for r in references["records"]}
    if len(refs) != 60:
        raise RuntimeError("AA duplicate evaluator identities")
    rows = []
    for item in probabilities["rows"]:
        key = (item["route"], item["sample_id"])
        ref = refs[key]
        if (item["frame_index"] != ref["frame_index"]
                or item["timestamp_ns"] != ref["timestamp_ns"]
                or item["rgb_sha256"] != ref["rgb_sha256"]):
            raise RuntimeError("AA RGB/evaluator identity mismatch")
        path = local_path(item["probability_path"])
        if sha(path) != item["probability_sha256"]:
            raise RuntimeError("AA probability hash drift")
        probability = np.load(path, allow_pickle=False).astype(np.float32)
        if probability.shape != (288, 800):
            raise RuntimeError("AA probability shape mismatch")
        t0 = time.perf_counter_ns()
        candidates = (decode_proposals(probability, threshold=probabilities["threshold"])
                      if method == "v2" else graph_decode(
                          probability, threshold=probabilities["threshold"],
                          max_gap_rows=max_gap_rows,
                          curvature_penalty=curvature_penalty,
                          spline_degree=spline_degree))
        t1 = time.perf_counter_ns()
        masks = {}
        for side, source in ref["side_masks"].items():
            mask_path = Path(source["path"])
            if sha(mask_path) != source["sha256"]:
                raise RuntimeError("AA side mask hash drift")
            masks[side] = np.asarray(Image.open(mask_path).convert("L")) == 255
        result = assess_methods(candidates, {"all_decoded": list(range(len(candidates)))},
                                masks["left"], masks["right"],
                                thresholds=thresholds)["all_decoded"]
        rows.append({"route": item["route"], "sample_id": item["sample_id"],
                     "frame_index": item["frame_index"],
                     "probability_sha256": item["probability_sha256"],
                     "candidate_count": len(candidates), "candidates": candidates,
                     "matched_sides": result["matched_sides"],
                     "unknown_candidate_count": result["unknown_candidate_count"],
                     "shifted_match_count": result["shifted_match_count"],
                     "assessments": result["assessments"],
                     "decode_ms": (t1-t0)/1e6,
                     "preprocess_and_model_ms": item["preprocess_and_model_ms"]})
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["route"]].append(row)
    summaries = {}
    for route, group in grouped.items():
        if len(group) != 30:
            raise RuntimeError("AA route coverage mismatch")
        summaries[route] = {
            "reference_ready_frames": 30,
            "two_side_frames": sum(len(r["matched_sides"]) == 2 for r in group),
            "left_match_frames": sum("left" in r["matched_sides"] for r in group),
            "right_match_frames": sum("right" in r["matched_sides"] for r in group),
            "unknown_candidates": sum(r["unknown_candidate_count"] for r in group),
            "shifted_match_total": sum(r["shifted_match_count"] for r in group),
            "empty_frames": sum(r["candidate_count"] == 0 for r in group),
            "p95_total_latency_ms": float(np.percentile(
                [r["decode_ms"] + r["preprocess_and_model_ms"] for r in group], 95))}
    output_dir.mkdir(parents=True)
    raw = output_dir / "eval_records.jsonl"
    with raw.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    decoder_file = (Path(decode_proposals.__code__.co_filename) if method == "v2"
                    else Path(graph_decode.__code__.co_filename))
    report = {"schema": "quan-aa2-decoder-validation-v1",
              "status": "DIAGNOSTIC_ONLY",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": sha(protocol_path),
              "probability_manifest_sha256": sha(probability_path),
              "reference_manifest_sha256": sha(reference_path),
              "decoder_sha256": sha(decoder_file),
              "method": method,
              "parameters": ({"max_gap_rows": max_gap_rows,
                              "curvature_penalty": curvature_penalty,
                              "spline_degree": spline_degree} if method == "graph" else {}),
              "script_sha256": sha(Path(__file__)),
              "record_count": len(rows), "summaries": summaries,
              "raw_records_path": str(raw), "raw_records_sha256": sha(raw),
              "claim_scope": "CARLA validation decoder diagnostic only",
              "warning_enabled": False}
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--probability", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--y-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", choices=("v2", "graph"), default="v2")
    parser.add_argument("--max-gap-rows", type=int, default=180)
    parser.add_argument("--curvature-penalty", type=float, default=0.5)
    parser.add_argument("--spline-degree", type=int, default=2)
    args = parser.parse_args()
    report = score(args.protocol, args.probability, args.reference,
                   args.y_lock, args.output_dir, method=args.method,
                   max_gap_rows=args.max_gap_rows,
                   curvature_penalty=args.curvature_penalty,
                   spline_degree=args.spline_degree)
    print(json.dumps({"status": report["status"], "summaries": report["summaries"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
