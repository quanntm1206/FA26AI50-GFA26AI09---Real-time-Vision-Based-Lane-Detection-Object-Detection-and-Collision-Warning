"""Fail-closed AD decision over the two pre-registered topology decoders."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.export_quan_lane_onnx import linux_path
from scripts.lock_quan_z2_validation import local_path
from scripts.validate_quan_carla_roadline_dynamic import sha


def finalize(protocol_path: Path, score_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("AD decision exists")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    score = json.loads(score_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-ad0-topology-protocol-v1"
            or protocol.get("status") != "LOCKED_BEFORE_DECODER_SCORING"
            or score.get("schema") != "quan-ad2-topology-development-score-v1"
            or score.get("status") != "DEVELOPMENT_DIAGNOSTIC"
            or score.get("protocol_sha256") != sha(protocol_path)
            or score.get("record_count") != 120
            or score.get("decoder_sha256") != protocol["sources"]["decoder"]["sha256"]
            or score.get("script_sha256") != protocol["sources"]["scorer"]["sha256"]):
        raise RuntimeError("AD decision source mismatch")
    for item in protocol["sources"].values():
        if sha(linux_path(item["path"])) != item["sha256"]:
            raise RuntimeError("AD locked source drift")
    raw_path = local_path(score["raw_records_path"])
    if sha(raw_path) != score["raw_records_sha256"]:
        raise RuntimeError("AD raw score drift")
    summaries = score["summaries"]
    routes = set(protocol["routes"])
    methods = set(protocol["methods"])
    if ({row["route"] for row in summaries} != routes
            or {row["method"] for row in summaries} != methods
            or len(summaries) != len(routes)*len(methods)):
        raise RuntimeError("AD method/route coverage mismatch")
    grouped = {method: [row for row in summaries if row["method"] == method]
               for method in methods}
    best_method = max(methods, key=lambda method: (
        min(row["two_side_frames"] for row in grouped[method]),
        sum(row["two_side_frames"] for row in grouped[method]),
        -sum(row["unknown_candidates"] for row in grouped[method])))
    gate = protocol["gate_before_confirmation"]
    best = grouped[best_method]
    eligible = all(
        row["two_side_frames"] >= gate["min_two_side_frames_each_route"]
        and row["unknown_candidates"] <= row["baseline_unknown_candidates"]
        and row["max_unsupported_gap_rows"] <= gate["max_unsupported_gap_rows"]
        and row["p95_total_proxy_ms"] <= gate["p95_total_proxy_ms_max"]
        for row in best)
    eligible = eligible and sum(row["shifted_match_total"] for row in best) <= gate["shifted_match_total_max"]
    result = {"schema": "quan-ad3-topology-decision-v1",
              "status": "GO_UNSEEN_CONFIRMATION_ELIGIBLE" if eligible else "NO_GO_TOPOLOGY_DECODER",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol": {"path": str(protocol_path), "sha256": sha(protocol_path)},
              "score": {"path": str(score_path), "sha256": sha(score_path),
                        "raw_records_path": str(raw_path),
                        "raw_records_sha256": score["raw_records_sha256"]},
              "best_method": best_method, "best_summaries": best,
              "all_summaries": summaries,
              "gate": gate,
              "confirmation_allowed": eligible,
              "confirmation_captured": False,
              "training_epochs_this_goal": 0,
              "capture_bytes_this_goal": 0,
              "claim_scope": "CARLA reused AA development, no unseen/road-real/physical/legal claim",
              "warning_enabled": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = finalize(args.protocol, args.score, args.output)
    print(json.dumps({"status": result["status"], "best_method": result["best_method"],
                      "confirmation_allowed": result["confirmation_allowed"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
