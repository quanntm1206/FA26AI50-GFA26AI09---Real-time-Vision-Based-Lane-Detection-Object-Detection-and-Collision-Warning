"""Lock two AB RGB-only component-trace variants after evaluator oracle audit."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


def lock(ab_protocol: Path, amended_protocol: Path, oracle_score: Path,
         decoder_path: Path, scorer_path: Path, output: Path) -> dict:
    if output.exists():
        raise RuntimeError("AB2 protocol exists")
    original = json.loads(ab_protocol.read_text(encoding="utf-8"))
    amended = json.loads(amended_protocol.read_text(encoding="utf-8"))
    oracle = json.loads(oracle_score.read_text(encoding="utf-8"))
    if (original.get("status") != "LOCKED_BEFORE_ORACLE_SCORING"
            or amended.get("status") != "AMENDED_AFTER_POLYNOMIAL_DIAGNOSTIC"
            or amended["amendment"]["original_protocol_sha256"] != sha(ab_protocol)
            or oracle.get("protocol_sha256") != sha(amended_protocol)
            or oracle.get("record_count") != 120):
        raise RuntimeError("AB2 oracle provenance mismatch")
    report = {"schema": "quan-ab2-component-trace-protocol-v1",
              "status": "LOCKED_BEFORE_RGB_COMPONENT_SCORING",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "sources": {name: {"path": str(path), "sha256": sha(path)}
                          for name, path in (("ab_protocol", ab_protocol),
                                             ("amended_protocol", amended_protocol),
                                             ("oracle_score", oracle_score),
                                             ("decoder", decoder_path),
                                             ("scorer", scorer_path))},
              "variants": [{"max_gap_rows": 180, "curvature_penalty": 0.5,
                            "spline_degree": 0},
                           {"max_gap_rows": 240, "curvature_penalty": 0.5,
                            "spline_degree": 0}],
              "selection_inputs": ["two_side_frames_each_route",
                                   "unknown_candidates", "shifted_match_total",
                                   "p95_total_latency_ms"],
              "gate": {"min_two_side_frames_each_route": 25,
                       "unknown_candidates_not_worse_than_frozen_v2_each": True,
                       "shifted_match_total_max": 0,
                       "p95_total_latency_ms_max": 33.3},
              "predictor_inputs": ["frozen RGB probability mask"],
              "predictor_excluded_inputs": ["map", "semantic", "pose", "depth",
                                            "oracle side masks", "legal labels"],
              "oracle_evaluator_only": True, "warning_enabled": False,
              "claim_scope": "CARLA validation RGB-only component association pilot"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ab-protocol", "amended-protocol", "oracle-score",
                 "decoder-path", "scorer-path", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = lock(args.ab_protocol, args.amended_protocol, args.oracle_score,
                  args.decoder_path, args.scorer_path, args.output)
    print(json.dumps({"status": result["status"], "sha256": sha(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
