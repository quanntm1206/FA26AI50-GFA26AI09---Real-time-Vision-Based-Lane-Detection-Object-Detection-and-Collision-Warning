"""Pre-register bounded AB offline oracle audit before scoring."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


def lock(aa_decision: Path, aa_protocol: Path, quality: Path,
         references: Path, probabilities: Path, y_lock: Path,
         output: Path) -> dict:
    if output.exists():
        raise RuntimeError("AB protocol exists")
    decision = json.loads(aa_decision.read_text(encoding="utf-8"))
    q = json.loads(quality.read_text(encoding="utf-8"))
    refs = json.loads(references.read_text(encoding="utf-8"))
    probs = json.loads(probabilities.read_text(encoding="utf-8"))
    if (decision.get("status") != "NO_GO_VALIDATION"
            or decision.get("confirmation_allowed") is not False
            or decision["protocol"]["sha256"] != sha(aa_protocol)
            or decision["quality"]["sha256"] != sha(quality)
            or q.get("status") != "READY_FOR_DECODER_SCORING"
            or refs.get("record_count") != 60
            or probs.get("record_count") != 60
            or refs.get("quality_sha256") != sha(quality)
            or probs.get("quality_sha256") != sha(quality)
            or refs.get("y_lock_sha256") != sha(y_lock)):
        raise RuntimeError("AB frozen source mismatch")
    sources = {name: {"path": str(path), "sha256": sha(path)} for name, path in (
        ("aa_decision", aa_decision), ("aa_protocol", aa_protocol),
        ("quality", quality), ("references", references),
        ("probabilities", probabilities), ("y_lock", y_lock))}
    report = {"schema": "quan-ab0-offline-oracle-protocol-v1",
              "status": "LOCKED_BEFORE_ORACLE_SCORING",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "sources": sources,
              "routes": q["selected_validation_routes"],
              "methods": ["reference_visible_support_sanity",
                          "probability_side_assignment_oracle"],
              "threshold": probs["threshold"],
              "dilation_tolerance_px": 20,
              "fit_degrees": [2, 3],
              "min_support_rows": 8,
              "gate": {"min_two_side_frames_each_route": 25,
                       "reference_ready_frames_each_route": 30,
                       "shifted_match_total_max": 0},
              "budget": {"new_capture_bytes": 0, "new_training_epochs": 0,
                         "max_offline_seconds": 1800},
              "oracle_evaluator_only": True,
              "predictor_oracle_access_allowed": False,
              "warning_enabled": False,
              "claim_scope": "CARLA offline upper-bound diagnostic only"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aa-decision", "aa-protocol", "quality", "references",
                 "probabilities", "y-lock", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = lock(args.aa_decision, args.aa_protocol, args.quality,
                  args.references, args.probabilities, args.y_lock, args.output)
    print(json.dumps({"status": report["status"], "sha256": sha(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
