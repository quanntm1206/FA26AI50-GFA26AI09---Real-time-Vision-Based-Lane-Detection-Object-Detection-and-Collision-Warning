"""Lock frozen AC side-logit topology ablation before decoder scoring."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


def lock(ac_decision: Path, ac_selection: Path, probabilities: Path,
         references: Path, support_audit: Path, y_lock: Path,
         decoder_script: Path, scorer_script: Path, output: Path) -> dict:
    if output.exists():
        raise RuntimeError("AD protocol exists")
    decision = json.loads(ac_decision.read_text(encoding="utf-8"))
    selected = json.loads(ac_selection.read_text(encoding="utf-8"))
    probs = json.loads(probabilities.read_text(encoding="utf-8"))
    refs = json.loads(references.read_text(encoding="utf-8"))
    audit = json.loads(support_audit.read_text(encoding="utf-8"))
    if (decision.get("status") != "NO_GO_DEVELOPMENT"
            or decision.get("confirmation_allowed") is not False
            or decision["validation_selection"]["sha256"] != sha(ac_selection)
            or selected.get("status") != "NO_GO_DEVELOPMENT"
            or selected.get("record_count") != 1440
            or probs.get("status") != "PROBABILITY_COMPLETE"
            or probs.get("record_count") != 60
            or probs.get("ac_decision_sha256") != sha(ac_decision)
            or probs.get("checkpoint_sha256") != decision["selected_checkpoint"]["sha256"]
            or refs.get("record_count") != 60
            or audit.get("record_count") != 60
            or audit.get("probability_manifest_sha256") != sha(probabilities)
            or audit.get("reference_manifest_sha256") != sha(references)):
        raise RuntimeError("AD frozen source status mismatch")
    sources = {name: {"path": str(path.resolve()), "sha256": sha(path)}
               for name, path in (("ac_decision", ac_decision),
                                  ("ac_selection", ac_selection),
                                  ("probabilities", probabilities),
                                  ("references", references),
                                  ("support_audit", support_audit),
                                  ("y_lock", y_lock),
                                  ("decoder", decoder_script),
                                  ("scorer", scorer_script))}
    report = {"schema": "quan-ad0-topology-protocol-v1",
              "status": "LOCKED_BEFORE_DECODER_SCORING",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "sources": sources,
              "checkpoint_sha256": decision["selected_checkpoint"]["sha256"],
              "routes": ["validation_Town04_road18", "fallback_Town05_road30"],
              "methods": ["component_anchor", "component_link"],
              "threshold": 0.5,
              "max_gap_rows": 180,
              "min_component_area_pixels": 100,
              "min_component_visible_rows": 8,
              "nearfield_anchor_bottom_y_min": 500,
              "max_links": 4,
              "selection_rule": "maximize minimum both-side frames across two routes; then total both-side; then fewer unknown candidates; reject if guard fails",
              "gate_before_confirmation": {
                  "min_two_side_frames_each_route": 25,
                  "unknown_candidates_not_worse_than_ac_each": True,
                  "shifted_match_total_max": 0,
                  "max_unsupported_gap_rows": 180,
                  "p95_total_proxy_ms_max": 33.3},
              "budget": {"new_training_epochs": 0,
                         "new_capture_bytes_before_validation_gate": 0,
                         "max_confirmation_capture_bytes_if_pass": 500_000_000,
                         "max_confirmation_carla_seconds_if_pass": 1800},
              "predictor_inputs": ["frozen AC RGB probability"],
              "predictor_excluded_inputs": ["map", "pose", "semantic", "depth",
                                            "evaluator masks", "legal labels"],
              "evaluator_only_inputs": ["CARLA visible-paint left/right masks", "Q0"],
              "warning_enabled": False,
              "claim_scope": "CARLA reused development only; not unseen confirmation or physical/legal accuracy"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ac-decision", "ac-selection", "probabilities", "references",
                 "support-audit", "y-lock", "decoder-script", "scorer-script",
                 "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = lock(args.ac_decision, args.ac_selection, args.probabilities,
                  args.references, args.support_audit, args.y_lock,
                  args.decoder_script, args.scorer_script, args.output)
    print(json.dumps({"status": result["status"], "sha256": sha(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
