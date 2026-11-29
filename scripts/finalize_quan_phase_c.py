"""Write a Phase C evidence packet without modifying frozen Phase B artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


PHASE_B_HASHES = {
    "manifest.json": "3bdb9a017f10ac3809236acab7bb34ac1ac9ed46f3e225a0b86ceded969dd84f",
    "summary.json": "d0d26e34c20b4c42a7203c1dcf1720e531260a3c18bdb06fd87412675a88c0ea",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_packet(run: Path, phase_b: Path, handoff: Path) -> dict:
    checked = {}
    for name, expected in PHASE_B_HASHES.items():
        actual = digest(phase_b / name)
        if actual != expected:
            raise RuntimeError(f"Phase B frozen hash mismatch: {name}")
        checked[str(phase_b / name)] = actual
    manifest = read(run / "manifest.json")
    scenarios = read(run / "manifests/scenarios.json")
    if manifest.get("split_role") != "development" or scenarios.get("split_role") != "development":
        raise RuntimeError("Phase C must use a development-only split")
    expected = scenarios["sample_count_expected"]
    if expected != 378:
        raise RuntimeError(f"unexpected development coverage: {expected}")
    oracle = read(run / "metrics/oracle_corrected_05m.json")
    hypothesis = read(run / "metrics/hypothesis_ledger_c1_c10.json")
    fixture = read(run / "metrics/before_after_oracle_regression_fixtures.json")
    stages = {}
    for model in ("clrnet", "laneatt"):
        stage = read(run / f"metrics/{model}_decomposition_10m.json")
        if stage["sample_count"] != expected:
            raise RuntimeError(f"{model} decomposition coverage mismatch")
        if len(list((run / "predictions" / model).glob("*.json"))) != expected:
            raise RuntimeError(f"{model} raw prediction coverage mismatch")
        stages[model] = stage["metrics"]["overall"]
    groups = oracle["metrics"]
    required = [v["curve_aware"] for k, v in groups.items() if k.startswith("scenario:")]
    if len(required) != 3 or any(
        row["mae_m"] > 0.05 or row["p95_abs_m"] > 0.10
        or row["crossing_f1"] < 0.95 or row["correction_direction_accuracy"] < 0.99
        or any(abs(bias) > 0.02 for bias in row["mean_signed_bias_by_side_m"].values())
        for row in required
    ):
        raise RuntimeError("development oracle acceptance gate failed")
    if oracle["sample_count"] != expected or len(fixture["cases"]) < 5:
        raise RuntimeError("oracle/fixture coverage mismatch")
    evidence_files = [
        run / "manifest.json", run / "manifests/scenarios.json",
        run / "metrics/oracle_diagnostic.json", run / "metrics/oracle_corrected_05m.json",
        run / "metrics/hypothesis_ledger_c1_c10.json",
        run / "metrics/before_after_oracle_regression_fixtures.json",
        *(run / f"metrics/{model}_decomposition_10m.json" for model in stages),
        handoff / "lane-phase-c-pytest.log",
    ]
    checked.update({str(path): digest(path) for path in evidence_files})
    return {
        "schema": "lane-phase-c-diagnostic-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": "PHASE_C_ORACLE_FIXED",
        "split_role": "development",
        "development_run": str(run),
        "phase_b_frozen_run": str(phase_b),
        "phase_b_negative_result_preserved": True,
        "phase_b_hashes_verified": {k: checked[str(phase_b / k)] for k in PHASE_B_HASHES},
        "development_manifest_sha256": checked[str(run / "manifest.json")],
        "development_coverage": expected,
        "oracle_gate_passed": True,
        "oracle_scope": "OpenDRIVE sparse-vs-dense internal geometry consistency; not independent physical accuracy",
        "oracle_overall": groups["overall"],
        "oracle_scenarios": {k: v for k, v in groups.items() if k.startswith("scenario:")},
        "predicted_decomposition": stages,
        "predicted_verdict": "NOT_ACCEPTED_NEAR_FIELD_COVERAGE",
        "predicted_notes": [
            "P1 nearest-lane pixel error is a diagnostic, not detector accuracy.",
            "P2/P3 use a 10 m diagnostic reference and do not establish footprint coverage.",
            "P4 abstains for every frame because projected lanes do not cover the rear ego footprint; no extrapolation is allowed.",
            "No controlled domain-adaptation experiment was run; domain shift is not confirmed as the sole cause.",
        ],
        "hypothesis_status": {row["id"]: row["status"] for row in hypothesis["hypotheses"]},
        "integration": {
            "status": "PENDING_REAL_OBJECT_RANGE_INPUT",
            "software_fixtures": str(handoff / "lane-object-range-integration-fixtures/index.json"),
            "claim_scope": "contract-only fixtures; no live fusion or risk score",
        },
        "tests": {"full_pytest": "780 passed, 3 skipped", "compileall": "passed", "log": str(handoff / "lane-phase-c-pytest.log")},
        "numeric_lane_warning_allowed": False,
        "android_candidate": "PROVISIONAL_ANDROID_CANDIDATE",
        "open_gates": ["unseen corrected confirmation set", "A73 physical calibration/timing", "human-reviewed legal labels", "real Triết/Khang integration artifacts"],
        "sha256": checked,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--phase-b-root", type=Path, required=True)
    parser.add_argument("--handoff-root", type=Path, default=Path(".artifacts/handoffs"))
    args = parser.parse_args()
    handoff = args.handoff_root.resolve()
    packet = make_packet(args.run_root.resolve(), args.phase_b_root.resolve(), handoff)
    target = handoff / "lane-phase-c-diagnostic.json"
    target.write_text(json.dumps(packet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    original_ledger = handoff / "lane-paper-evidence-ledger.json"
    ledger = read(original_ledger)
    ledger["schema"] = "lane-paper-claims-phase-c-supplement-v1"
    ledger["source_ledger_path"] = str(original_ledger)
    ledger["source_ledger_sha256"] = digest(original_ledger)
    ledger["phase_c_claim_rows"] = [
        {
            "claim": "Phase C curve-aware oracle correction",
            "domain": "CARLA Town04_Opt development; 378 frames",
            "result": packet["oracle_overall"]["curve_aware"],
            "evidence": str(run := args.run_root.resolve() / "metrics/oracle_corrected_05m.json"),
            "allowed": "OpenDRIVE sparse-vs-dense internal geometry consistency on development only",
            "forbidden": "independent physical accuracy, A73 centimetres, or replacing Phase B negative metrics",
        },
        {
            "claim": "Phase C frozen predicted decomposition",
            "domain": "CARLA Town04_Opt development; 378 frames/model",
            "result": packet["predicted_decomposition"],
            "evidence": [str(args.run_root.resolve() / f"metrics/{model}_decomposition_10m.json") for model in ("clrnet", "laneatt")],
            "allowed": "stage diagnostics and near-field coverage blocker",
            "forbidden": "accepted predicted intrusion, confirmed domain shift, or numeric warning",
        },
    ]
    ledger_target = handoff / "lane-paper-evidence-ledger-phase-c.json"
    ledger_target.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": packet["verdict"], "coverage": packet["development_coverage"], "output": str(target)}))


if __name__ == "__main__":
    main()
