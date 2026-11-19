"""Locked paired AD topology ablation on frozen RGB side probabilities."""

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
from scripts.export_quan_lane_onnx import linux_path
from scripts.quan_ad_topology_decoder import decode_proposals
from scripts.validate_quan_carla_roadline_dynamic import sha


def score(protocol_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("AD score output exists")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-ad0-topology-protocol-v1"
            or protocol.get("status") != "LOCKED_BEFORE_DECODER_SCORING"
            or protocol.get("warning_enabled") is not False):
        raise RuntimeError("AD protocol mismatch")
    for item in protocol["sources"].values():
        if sha(linux_path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"AD locked source drift: {item['path']}")
    sources = protocol["sources"]
    probabilities = json.loads(linux_path(sources["probabilities"]["path"])
                               .read_text(encoding="utf-8"))
    references = json.loads(linux_path(sources["references"]["path"])
                            .read_text(encoding="utf-8"))
    baseline = json.loads(linux_path(sources["ac_selection"]["path"])
                          .read_text(encoding="utf-8"))
    y = json.loads(linux_path(sources["y_lock"]["path"])
                   .read_text(encoding="utf-8"))
    if (probabilities.get("status") != "PROBABILITY_COMPLETE"
            or probabilities.get("record_count") != 60
            or references.get("record_count") != 60
            or baseline.get("status") != "NO_GO_DEVELOPMENT"
            or baseline.get("selection_checkpoint_frozen") is not True):
        raise RuntimeError("AD frozen input status mismatch")
    q0_item = y["files"]["q0"]
    q0_path = linux_path(q0_item["path"])
    if sha(q0_path) != q0_item["sha256"]:
        raise RuntimeError("AD Q0 source drift")
    q0 = json.loads(q0_path.read_text(encoding="utf-8"))
    thresholds = {key: q0["metric"][key] for key in (
        "row_distance_px_max", "min_visible_overlap_rows", "min_paint_row_recall",
        "min_conditional_alignment")}
    refs = {(r["route"], r["sample_id"]): r for r in references["records"]}
    if len(refs) != 60:
        raise RuntimeError("AD duplicate reference identity")
    baseline_raw = linux_path(baseline["raw_records_path"])
    if sha(baseline_raw) != baseline["raw_records_sha256"]:
        raise RuntimeError("AD AC raw baseline drift")
    selected = baseline["selection"]
    epoch = selected[0]["epoch"]
    threshold = selected[0]["threshold"]
    prior_rows = [json.loads(line) for line in baseline_raw.read_text(
        encoding="utf-8").splitlines()]
    prior = {(r["route"], r["sample_id"]): r for r in prior_rows
             if r["epoch"] == epoch and r["threshold"] == threshold}
    if epoch != 5 or threshold != 0.5 or len(prior) != 60:
        raise RuntimeError("AD AC selected baseline mismatch")
    rows = []
    for item in probabilities["rows"]:
        key = (item["route"], item["sample_id"])
        ref = refs[key]
        old = prior[key]
        if (item["rgb_sha256"] != ref["rgb_sha256"]
                or item["rgb_sha256"] != old["rgb_sha256"]
                or item["timestamp_ns"] != ref["timestamp_ns"]
                or item["frame_index"] != ref["frame_index"]
                or item["frame_index"] != old["frame_index"]):
            raise RuntimeError("AD paired frame identity mismatch")
        path = linux_path(item["probability_path"])
        if sha(path) != item["probability_sha256"]:
            raise RuntimeError("AD probability hash drift")
        array = np.load(path, allow_pickle=False).astype(np.float32)
        if array.shape != (3, 288, 800):
            raise RuntimeError("AD probability shape mismatch")
        masks = {}
        for side, source in ref["side_masks"].items():
            mask_path = linux_path(source["path"])
            if sha(mask_path) != source["sha256"]:
                raise RuntimeError("AD evaluator mask drift")
            masks[side] = np.asarray(Image.open(mask_path).convert("L")) == 255
        for method in protocol["methods"]:
            t0 = time.perf_counter_ns()
            candidates = decode_proposals(array, method=method,
                                          threshold=protocol["threshold"],
                                          max_gap_rows=protocol["max_gap_rows"])
            t1 = time.perf_counter_ns()
            result = assess_methods(candidates,
                                    {"all": list(range(len(candidates)))},
                                    masks["left"], masks["right"],
                                    thresholds=thresholds)["all"]
            if any(candidate["warning_enabled"] is not False
                   or candidate["numeric_ready"] is not False
                   for candidate in candidates):
                raise RuntimeError("AD candidate safety contract mismatch")
            rows.append({"method": method, "route": item["route"],
                         "sample_id": item["sample_id"],
                         "frame_index": item["frame_index"],
                         "rgb_sha256": item["rgb_sha256"],
                         "probability_sha256": item["probability_sha256"],
                         "candidate_count": len(candidates),
                         "candidates": candidates,
                         "matched_sides": result["matched_sides"],
                         "unknown_candidate_count": result["unknown_candidate_count"],
                         "shifted_match_count": result["shifted_match_count"],
                         "assessments": result["assessments"],
                         "baseline_matched_sides": old["matched_sides"],
                         "baseline_unknown_candidates": old["unknown_candidate_count"],
                         "preprocess_ms": item["preprocess_ms"],
                         "model_ms": item["model_ms"],
                         "decode_ms": (t1-t0)/1e6,
                         "total_proxy_ms": item["preprocess_ms"] + item["model_ms"]
                                           + (t1-t0)/1e6})
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["route"])].append(row)
    summaries = []
    for (method, route), group in sorted(grouped.items()):
        if len(group) != 30:
            raise RuntimeError("AD method/route coverage mismatch")
        group.sort(key=lambda row: row["frame_index"])
        if [r["frame_index"] for r in group] != list(range(30)):
            raise RuntimeError("AD frame order mismatch")
        summaries.append({"method": method, "route": route,
                          "frames": len(group),
                          "two_side_frames": sum(len(r["matched_sides"]) == 2 for r in group),
                          "baseline_two_side_frames": sum(len(r["baseline_matched_sides"]) == 2
                                                          for r in group),
                          "unknown_to_two_side": sum(len(r["baseline_matched_sides"]) < 2
                                                     and len(r["matched_sides"]) == 2 for r in group),
                          "two_side_to_unknown": sum(len(r["baseline_matched_sides"]) == 2
                                                     and len(r["matched_sides"]) < 2 for r in group),
                          "unknown_candidates": sum(r["unknown_candidate_count"] for r in group),
                          "baseline_unknown_candidates": sum(r["baseline_unknown_candidates"]
                                                             for r in group),
                          "shifted_match_total": sum(r["shifted_match_count"] for r in group),
                          "max_unsupported_gap_rows": max(
                              (candidate["max_unsupported_gap_rows"]
                               for r in group for candidate in r["candidates"]), default=0),
                          "p50_total_proxy_ms": float(np.percentile(
                              [r["total_proxy_ms"] for r in group], 50)),
                          "p95_total_proxy_ms": float(np.percentile(
                              [r["total_proxy_ms"] for r in group], 95))})
    output_dir.mkdir(parents=True)
    raw_path = output_dir / "eval_records.jsonl"
    with raw_path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    report = {"schema": "quan-ad2-topology-development-score-v1",
              "status": "DEVELOPMENT_DIAGNOSTIC",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": sha(protocol_path),
              "script_sha256": sha(Path(__file__)),
              "decoder_sha256": sha(Path(decode_proposals.__code__.co_filename)),
              "record_count": len(rows), "summaries": summaries,
              "raw_records_path": str(raw_path),
              "raw_records_sha256": sha(raw_path),
              "runtime_scope": "model and decoder timed on preloaded RGB/probability in WSL, separate passes; proxy not APK/device end-to-end",
              "predictor_inputs": ["RGB"],
              "oracle_evaluator_only": True,
              "warning_enabled": False}
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = score(args.protocol, args.output_dir)
    print(json.dumps({"status": report["status"], "summaries": report["summaries"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
