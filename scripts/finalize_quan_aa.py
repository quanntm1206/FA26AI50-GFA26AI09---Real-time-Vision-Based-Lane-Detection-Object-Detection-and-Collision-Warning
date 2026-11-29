"""Fail-closed AA decision from pre-registered validation evidence."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


def finalize(protocol_path: Path, quality_path: Path, baseline_path: Path,
             graph_paths: list[Path], output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("AA decision exists")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-aa0-curve-decoder-protocol-v1"
            or quality.get("status") != "READY_FOR_DECODER_SCORING"
            or quality.get("protocol_sha256") != sha(protocol_path)
            or baseline.get("method") != "v2"
            or baseline.get("record_count") != 60):
        raise RuntimeError("AA source status mismatch")
    routes = set(quality["selected_validation_routes"])
    if len(routes) != 2 or set(baseline["summaries"]) != routes:
        raise RuntimeError("AA validation routes mismatch")
    reports = []
    seen = set()
    for path in graph_paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        params = report.get("parameters", {})
        key = (params.get("max_gap_rows"), params.get("curvature_penalty"),
               params.get("spline_degree"))
        if (report.get("method") != "graph" or report.get("record_count") != 60
                or report.get("protocol_sha256") != sha(protocol_path)
                or report.get("probability_manifest_sha256") != baseline["probability_manifest_sha256"]
                or report.get("reference_manifest_sha256") != baseline["reference_manifest_sha256"]
                or set(report["summaries"]) != routes or key in seen):
            raise RuntimeError("AA graph score source/combination mismatch")
        seen.add(key)
        reports.append((path, report))
    expected = {(gap, penalty, degree)
                for gap in protocol["search_space"]["graph_gap_rows"]
                for penalty in protocol["search_space"]["graph_curvature_penalty"]
                for degree in protocol["search_space"]["spline_degree"]}
    if seen != expected or len(seen) > protocol["search_space"]["max_parameter_combinations_total"]:
        raise RuntimeError("AA graph search space incomplete/drifted")
    def rank(item: tuple[Path, dict]) -> tuple:
        report = item[1]
        counts = [report["summaries"][route]["two_side_frames"] for route in sorted(routes)]
        return (min(counts), sum(counts),
                -sum(report["summaries"][route]["unknown_candidates"] for route in routes))
    best_path, best = max(reports, key=rank)
    gate = protocol["gate_before_confirmation"]
    eligible = all(
        best["summaries"][route]["two_side_frames"] >= gate["min_two_side_frames_each_validation_episode"]
        and best["summaries"][route]["reference_ready_frames"] == gate["reference_ready_frames_each"]
        and best["summaries"][route]["unknown_candidates"] <= baseline["summaries"][route]["unknown_candidates"]
        and best["summaries"][route]["p95_total_latency_ms"] <= gate["p95_total_latency_ms_max"]
        for route in routes)
    eligible = eligible and sum(best["summaries"][route]["shifted_match_total"]
                                for route in routes) <= gate["shifted_match_total_max"]
    result = {"schema": "quan-aa4-curve-decoder-decision-v1",
              "status": "GO_CONFIRMATION_ELIGIBLE" if eligible else "NO_GO_VALIDATION",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol": {"path": str(protocol_path), "sha256": sha(protocol_path)},
              "quality": {"path": str(quality_path), "sha256": sha(quality_path)},
              "baseline": {"path": str(baseline_path), "sha256": sha(baseline_path),
                           "summaries": baseline["summaries"]},
              "graph_scores": [{"path": str(path), "sha256": sha(path),
                                "parameters": report["parameters"],
                                "summaries": report["summaries"]}
                               for path, report in reports],
              "best_graph": {"path": str(best_path), "sha256": sha(best_path),
                             "parameters": best["parameters"],
                             "summaries": best["summaries"]},
              "confirmation_allowed": eligible,
              "confirmation_captured": False,
              "gate": gate,
              "claim_scope": "CARLA validation decoder pilot; no road-real/physical/legal claim",
              "warning_enabled": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--graph", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = finalize(args.protocol, args.quality, args.baseline, args.graph, args.output)
    print(json.dumps({"status": report["status"], "best_graph": report["best_graph"]["parameters"],
                      "confirmation_allowed": report["confirmation_allowed"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
