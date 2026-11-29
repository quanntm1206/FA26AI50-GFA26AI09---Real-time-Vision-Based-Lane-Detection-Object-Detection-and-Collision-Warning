"""Freeze Y0–Y4 development decision; never infer a passing gate from test data."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


def finalize(protocol_path: Path, score_path: Path, runtime_path: Path,
             gallery_path: Path, test_log_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("decision already exists; use new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    score = json.loads(score_path.read_text(encoding="utf-8"))
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    gallery = json.loads(gallery_path.read_text(encoding="utf-8"))
    test_tail = test_log_path.read_text(encoding="utf-8", errors="replace")
    if (protocol.get("schema") != "quan-y0-proposal-recall-protocol-v1"
            or score.get("schema") != "quan-y2-frozen-proposal-recall-v1"
            or score.get("status") != "DEVELOPMENT_DIAGNOSTIC_ONLY"
            or score.get("frame_count") != 60
            or runtime.get("status") != "TIMING_COMPLETE"
            or gallery.get("entry_count") != 60
            or gallery.get("source_summary_sha256") != sha(score_path)
            or "912 passed, 4 skipped" not in test_tail):
        raise RuntimeError("Y final evidence incomplete")
    gate = protocol["development_candidate_gate"]
    computed = {}
    for model in protocol["models"]:
        numbers = {source: score["summaries"][source]["models"][model]
                   ["two_matched_side_frames"]
                   for source in protocol["development_sources"]}
        reference = {source: score["summaries"][source]["reference_ready_frames"]
                     for source in protocol["development_sources"]}
        shifted = sum(score["summaries"][source]["models"][model]
                      ["shifted_match_total"]
                      for source in protocol["development_sources"])
        valid = (all(value >= gate["min_two_side_frames_each_episode"]
                     for value in numbers.values())
                 and all(value == gate["reference_ready_required_each"]
                         for value in reference.values())
                 and shifted <= gate["shifted_match_total_max"]
                 and runtime["results"][model]["invalid_lanes_total"] == 0)
        if score["development_eligibility"][model] != valid:
            raise RuntimeError("Y development eligibility mismatch")
        computed[model] = {"eligible": valid, "two_side_frames": numbers,
                           "reference_ready_frames": reference,
                           "shifted_match_total": shifted,
                           "p50_ms": runtime["results"][model]["p50_total_ms"],
                           "p95_ms": runtime["results"][model]["p95_total_ms"]}
    any_eligible = any(row["eligible"] for row in computed.values())
    if any_eligible:
        raise RuntimeError("at least one candidate eligible; Y4 confirmation required")
    sources = {name: {"path": str(path), "sha256": sha(path)} for name, path in (
        ("protocol", protocol_path), ("score", score_path), ("runtime", runtime_path),
        ("gallery", gallery_path), ("full_python_tests", test_log_path))}
    decision = {"schema": "quan-y4-frozen-proposal-decision-v1",
                "status": "NO_GO_DEVELOPMENT",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "claim_scope": "CARLA previously-seen development diagnostic only",
                "models": computed, "sources": sources,
                "y4_confirmation": "SKIPPED_PRE_REGISTERED_GATE_NOT_MET",
                "new_carla_capture_count": 0,
                "reason_codes": ["TOWN04_TWO_SIDE_PROPOSAL_RECALL_BELOW_GATE",
                                 "NO_MODEL_ELIGIBLE_FOR_UNSEEN_CONFIRMATION"],
                "warning_enabled": False,
                "external_gates_pending": ["A73 physical calibration",
                                           "human-adjudicated legal labels"]}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(decision, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return decision


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "score", "runtime", "gallery", "test-log", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = finalize(args.protocol, args.score, args.runtime, args.gallery,
                      args.test_log, args.output)
    print(json.dumps({"status": result["status"], "models": result["models"],
                      "y4_confirmation": result["y4_confirmation"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
