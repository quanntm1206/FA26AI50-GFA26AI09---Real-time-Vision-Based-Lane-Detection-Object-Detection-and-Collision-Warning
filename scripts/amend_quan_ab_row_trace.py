"""Declare post-hoc AB row-trace sanity amendment before running it."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


def amend(protocol_path: Path, polynomial_score_path: Path,
          output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("AB amendment exists")
    original = json.loads(protocol_path.read_text(encoding="utf-8"))
    score = json.loads(polynomial_score_path.read_text(encoding="utf-8"))
    if (original.get("schema") != "quan-ab0-offline-oracle-protocol-v1"
            or original.get("status") != "LOCKED_BEFORE_ORACLE_SCORING"
            or score.get("protocol_sha256") != sha(protocol_path)
            or score.get("status") != "EVALUATOR_ONLY_DIAGNOSTIC"):
        raise RuntimeError("AB amendment source mismatch")
    report = {**original,
              "schema": "quan-ab0b-row-trace-amendment-v1",
              "status": "AMENDED_AFTER_POLYNOMIAL_DIAGNOSTIC",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "amendment": {
                  "original_protocol_path": str(protocol_path),
                  "original_protocol_sha256": sha(protocol_path),
                  "inspected_polynomial_score_path": str(polynomial_score_path),
                  "inspected_polynomial_score_sha256": sha(polynomial_score_path),
                  "reason": "Polynomial projection is not a true visible-pixel oracle; add direct row trace for evaluator sanity. Post-hoc diagnostic, not primary method selection.",
                  "primary_gate_unchanged": True},
              "methods": ["reference_row_trace",
                          "probability_row_trace_oracle"],
              "fit_degrees": [0],
              "claim_scope": "post-hoc CARLA evaluator sanity diagnostic only"}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--polynomial-score", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = amend(args.protocol, args.polynomial_score, args.output)
    print(json.dumps({"status": result["status"], "sha256": sha(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
