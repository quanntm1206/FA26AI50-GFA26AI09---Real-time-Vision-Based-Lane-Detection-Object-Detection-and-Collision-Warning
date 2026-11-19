"""Evidence-only Phase E paper packet; never mutates source artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence(path: Path, expected: str | None = None) -> dict:
    if not path.is_file():
        raise RuntimeError(f"evidence missing: {path}")
    actual = sha(path)
    if expected is not None and actual != expected:
        raise RuntimeError(f"evidence hash mismatch: {path}")
    return {"path": str(path.resolve()), "sha256": actual}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--handoff-root", type=Path, default=Path(".artifacts/handoffs"))
    args = parser.parse_args()
    root = args.handoff_root.resolve()
    comparison = read(args.comparison)
    b = read(root / "lane-phase-b-report.json")
    c = read(root / "lane-phase-c-diagnostic.json")
    d = read(root / "lane-phase-d-report.json")
    if comparison.get("selection_split") != "validation" or comparison.get("test_used_for_selection") is not False:
        raise RuntimeError("comparison selection provenance invalid")
    if c.get("split_role") != "development" or d.get("split_role") != "development":
        raise RuntimeError("C/D split provenance invalid")
    sources = {
        "comparison": evidence(args.comparison),
        "phase_b_report": evidence(root / "lane-phase-b-report.json"),
        "phase_c_report": evidence(root / "lane-phase-c-diagnostic.json"),
        "phase_d_report": evidence(root / "lane-phase-d-report.json"),
        "phase_b_manifest": evidence(Path(b["carla"]["manifest_path"]), b["carla"]["manifest_sha256"]),
        "phase_b_summary": evidence(Path(b["carla"]["summary_path"]), b["carla"]["summary_sha256"]),
        "phase_c_manifest": evidence(Path(c["development_run"]) / "manifest.json", c["development_manifest_sha256"]),
        "phase_d_manifest": evidence(Path(d["development_run"]) / "manifest.json"),
        "phase_d_metrics": evidence(Path(d["development_run"]) / "metrics.json"),
    }
    screening = []
    for row in comparison["seed17_screening"]:
        if row["coverage"] != 9675 or not row["evidence_pass"]:
            raise RuntimeError(f"screening coverage/evidence invalid: {row['model_id']}")
        raw = evidence(Path(row["raw_evaluator_output"]), row["raw_evaluator_sha256"])
        screening.append({"model": row["model_id"], "seed": row["seed"], "f1": row["f1"],
                          "precision": row["precision"], "recall": row["recall"], "coverage": row["coverage"],
                          "raw_evaluator": raw, "run_id": row["run_id"]})
    if len(screening) != 6:
        raise RuntimeError("expected six CULane screening rows")
    confirmations = []
    for row in comparison["confirmation_runs"]:
        if row["coverage"] != 9675 or row["seed"] not in (17, 29, 43):
            raise RuntimeError("confirmation provenance invalid")
        confirmations.append({"model": row["model_id"], "seed": row["seed"], "f1": row["f1"],
            "raw_evaluator": evidence(Path(row["raw_evaluator_output"]), row["raw_evaluator_sha256"]),
            "checkpoint_sha256": row["checkpoint_sha256"]})
    if len(confirmations) != 6:
        raise RuntimeError("expected six three-seed confirmation rows")
    aggregate = [{"model": row["model_id"], "seeds": row["seeds"], "mean_f1": row["validation_f1_mean"],
                  "std_population_f1": row["validation_f1_std_population"]} for row in comparison["confirmation_aggregate"]]
    phase_b = [{"model": model, **{key: metrics[key] for key in ("samples", "valid_intrusion", "unknown", "unknown_rate", "intrusion_mae_m", "intrusion_p95_abs_m", "crossing_f1")},
                "source": evidence(Path(b["carla"]["run_root"]) / "metrics" / f"{model}_coverage_v2.json")}
               for model, metrics in ((model, b["carla"]["metrics"][model]["overall"]) for model in ("oracle", "clrnet", "laneatt"))]
    phase_c_source = Path(c["development_run"]) / "metrics/oracle_corrected_05m.json"
    phase_c = {"samples": c["development_coverage"], "overall": c["oracle_overall"],
               "curve": c["oracle_scenarios"]["scenario:curve_flat_day"], "source": evidence(phase_c_source)}
    phase_d = [{"model": model, "variant": variant, **d["model_results"][model]["overall"][variant]}
               for model in ("clrnet", "laneatt") for variant in ("D0", "D1", "D2")]
    packet = {"schema": "lane-phase-e-paper-evidence-v1", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_domains": {"standalone_detection": "CULane official validation 9675", "phase_b": "CARLA frozen final 990 negative",
                          "phase_c": "CARLA development 378, shared OpenDRIVE internal geometry consistency",
                          "phase_d": "CARLA development 378, predicted current-footprint, conditional errors"},
        "source_artifacts": sources, "standalone_detection": {"screening_seed17": screening, "confirmation_per_seed": confirmations,
            "confirmation_aggregate": aggregate},
        "phase_b_frozen_negative": phase_b, "phase_c_oracle": phase_c, "phase_d_predicted": phase_d,
        "no_unseen_confirmation": d["unseen_confirmation_run"] is None,
        "numeric_lane_warning_allowed": False,
        "forbidden_claims": ["A73 lane accuracy or FPS", "real-world centimet lane intrusion", "SOTA", "Phase C replaces Phase B final", "conditional MAE on all frames", "calibrated Phase D uncertainty", "confirmed simulator domain shift as sole cause"],
    }
    output = root / "lane-phase-e-paper-evidence.json"
    output.write_text(json.dumps(packet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    prior = root / "lane-paper-evidence-ledger-phase-d.json"
    ledger = {"schema": "lane-paper-evidence-ledger-phase-e-v1", "prior_ledger": evidence(prior),
              "packet": evidence(output), "claims": [
                  {"id": "E-CULANE", "allowed": "six-model validation comparison and two three-seed mean/std", "forbidden": "SOTA or test-based selection", "domain": "CULane", "split_role": "validation", "evidence": sources["comparison"], "strength": "official evaluator plus raw outputs"},
                  {"id": "E-CARLA-B", "allowed": "frozen 990-frame negative simulator result", "forbidden": "physical accuracy", "domain": "CARLA", "split_role": "final", "evidence": sources["phase_b_summary"], "strength": "frozen simulator result"},
                  {"id": "E-CARLA-C", "allowed": "sparse/dense OpenDRIVE geometry consistency on 378 development frames", "forbidden": "independent GT or real-world centimet", "domain": "CARLA", "split_role": "development", "evidence": phase_c["source"], "strength": "shared-source internal consistency"},
                  {"id": "E-CARLA-D", "allowed": "D0/D1/D2 coverage plus conditional error and adjusted F1; numeric rejected", "forbidden": "conditional MAE as full-frame error or calibrated uncertainty", "domain": "CARLA", "split_role": "development", "evidence": sources["phase_d_metrics"], "strength": "development-only negative evidence"},
              ]}
    (root / "lane-paper-evidence-ledger-phase-e.json").write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "READY", "screening": len(screening), "confirmation": len(confirmations), "packet": str(output)}))


if __name__ == "__main__":
    main()
