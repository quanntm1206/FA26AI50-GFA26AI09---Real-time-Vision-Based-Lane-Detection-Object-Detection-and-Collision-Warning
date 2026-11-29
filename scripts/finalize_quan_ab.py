"""Fail-closed AB decision from offline oracle and two pre-registered RGB variants."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


def finalize(protocol_path: Path, baseline_path: Path, variant_paths: list[Path],
             output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("AB decision exists")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-ab2-component-trace-protocol-v1"
            or protocol.get("status") != "LOCKED_BEFORE_RGB_COMPONENT_SCORING"
            or baseline.get("method") != "v2"):
        raise RuntimeError("AB source status mismatch")
    for item in protocol["sources"].values():
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError("AB locked source drift")
    oracle_path = Path(protocol["sources"]["oracle_score"]["path"])
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    oracle_rows = [row for row in oracle["summaries"]
                   if row["method"] == "probability_row_trace_oracle"]
    if (len(oracle_rows) != 2
            or any(row["two_side_frames"] != 30 for row in oracle_rows)):
        raise RuntimeError("AB evaluator oracle did not establish 30/30 support")
    reports = []
    observed = set()
    routes = set(baseline["summaries"])
    for path in variant_paths:
        score = json.loads(path.read_text(encoding="utf-8"))
        params = score.get("parameters")
        key = (params["max_gap_rows"], params["curvature_penalty"],
               params["spline_degree"])
        if (score.get("schema") != "quan-ab2-component-trace-validation-v1"
                or score.get("method") != "component_trace"
                or score.get("record_count") != 60
                or score.get("decoder_sha256") != protocol["sources"]["decoder"]["sha256"]
                or score.get("script_sha256") != protocol["sources"]["scorer"]["sha256"]
                or set(score["summaries"]) != routes or key in observed):
            raise RuntimeError("AB variant provenance/coverage mismatch")
        observed.add(key)
        reports.append((path, score))
    expected = {(v["max_gap_rows"], v["curvature_penalty"],
                 v["spline_degree"]) for v in protocol["variants"]}
    if observed != expected:
        raise RuntimeError("AB variant coverage mismatch")
    best_path, best = max(reports, key=lambda item: (
        min(item[1]["summaries"][route]["two_side_frames"] for route in routes),
        sum(item[1]["summaries"][route]["two_side_frames"] for route in routes),
        -sum(item[1]["summaries"][route]["unknown_candidates"] for route in routes)))
    gate = protocol["gate"]
    eligible = all(
        best["summaries"][route]["two_side_frames"] >= gate["min_two_side_frames_each_route"]
        and best["summaries"][route]["unknown_candidates"] <= baseline["summaries"][route]["unknown_candidates"]
        and best["summaries"][route]["p95_total_latency_ms"] <= gate["p95_total_latency_ms_max"]
        for route in routes)
    eligible = eligible and sum(best["summaries"][route]["shifted_match_total"]
                                for route in routes) <= gate["shifted_match_total_max"]
    result = {"schema": "quan-ab3-instance-support-decision-v1",
              "status": "GO_UNSEEN_CONFIRMATION_ELIGIBLE" if eligible else "NO_GO_COMPONENT_TRACE",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol": {"path": str(protocol_path), "sha256": sha(protocol_path)},
              "oracle": {"path": str(oracle_path), "sha256": sha(oracle_path),
                         "probability_oracle_summaries": oracle_rows},
              "baseline": {"path": str(baseline_path), "sha256": sha(baseline_path),
                           "summaries": baseline["summaries"]},
              "variants": [{"path": str(path), "sha256": sha(path),
                            "parameters": score["parameters"],
                            "summaries": score["summaries"]}
                           for path, score in reports],
              "best_variant": {"path": str(best_path), "sha256": sha(best_path),
                               "parameters": best["parameters"],
                               "summaries": best["summaries"]},
              "confirmation_allowed": eligible,
              "new_capture_bytes": 0, "new_training_epochs": 0,
              "failure_stage": "RGB-only component identity/linking and sparse-curve reconstruction, not absent probability support",
              "claim_scope": "CARLA validation diagnostic; oracle evaluator-only; no road-real/physical/legal claim",
              "warning_enabled": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--variant", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = finalize(args.protocol, args.baseline, args.variant, args.output)
    print(json.dumps({"status": result["status"],
                      "confirmation_allowed": result["confirmation_allowed"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
