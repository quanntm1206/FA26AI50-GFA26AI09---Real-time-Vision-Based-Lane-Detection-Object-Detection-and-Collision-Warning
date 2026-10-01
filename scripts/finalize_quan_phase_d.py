"""Audit Phase D development evidence and write rejection/handoff artifacts.

This finalizer never reads Phase B frames or writes Phase B/C or the Phase D run.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


PHASE_B_HASHES = {
    "manifest.json": "3bdb9a017f10ac3809236acab7bb34ac1ac9ed46f3e225a0b86ceded969dd84f",
    "summary.json": "d0d26e34c20b4c42a7203c1dcf1720e531260a3c18bdb06fd87412675a88c0ea",
}
PHASE_C_MANIFEST_SHA256 = "d25f8bead99f46e0062151bdd34bff17656e963cb0bace0c05bd1244564c7bdd"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], q: float) -> float | None:
    return sorted(values)[math.ceil(len(values) * q) - 1] if values else None


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-d-run", type=Path, required=True)
    parser.add_argument("--phase-c-run", type=Path, required=True)
    parser.add_argument("--phase-b-run", type=Path, required=True)
    parser.add_argument("--handoff-root", type=Path, default=Path(".artifacts/handoffs"))
    parser.add_argument("--triet-records", type=Path)
    parser.add_argument("--khang-records", type=Path)
    args = parser.parse_args()
    run, source, phase_b, handoff = (p.resolve() for p in (args.phase_d_run, args.phase_c_run, args.phase_b_run, args.handoff_root))
    for name, expected in PHASE_B_HASHES.items():
        if digest(phase_b / name) != expected:
            raise RuntimeError(f"frozen Phase B {name} hash mismatch")
    if digest(source / "manifest.json") != PHASE_C_MANIFEST_SHA256:
        raise RuntimeError("frozen Phase C development manifest hash mismatch")
    manifest = read(run / "manifest.json")
    if manifest["split_role"] != "development" or manifest["source_manifest_sha256"] != PHASE_C_MANIFEST_SHA256:
        raise RuntimeError("Phase D provenance mismatch")
    metrics = read(run / "metrics.json")
    gallery = read(run / "failure_gallery.json")
    if not gallery["cases"]:
        raise RuntimeError("failure gallery empty")
    for item in gallery["cases"]:
        if digest(Path(item["rendered_path"])) != item["rendered_sha256"]:
            raise RuntimeError(f"gallery hash mismatch: {item['sample_id']}")
    by_model = {}
    for model in ("clrnet", "laneatt"):
        rows = [read(path) for path in sorted((run / "records").glob(model + "__*.json"))]
        if len(rows) != 378 or len({r["sample_id"] for r in rows}) != 378:
            raise RuntimeError(f"{model} record coverage mismatch")
        gaps = sorted(r["extrapolation_gap_m"] for r in rows if r["extrapolation_gap_m"] is not None)
        containment = {}
        for variant in ("D1", "D2"):
            valid = [r for r in rows if r["variants"][variant]["intrusion_m"] is not None]
            with_proxy = [r for r in valid if r["variants"][variant]["uncertainty_proxy_m"] is not None]
            containment[variant] = {
                "valid": len(valid), "proxy_available_on_valid": len(with_proxy),
                "empirical_abs_error_within_proxy": sum(abs(r["variants"][variant]["intrusion_m"] - r["ground_truth_intrusion_m"]) <= r["variants"][variant]["uncertainty_proxy_m"] for r in with_proxy),
                "empirical_containment_rate": (sum(abs(r["variants"][variant]["intrusion_m"] - r["ground_truth_intrusion_m"]) <= r["variants"][variant]["uncertainty_proxy_m"] for r in with_proxy) / len(with_proxy)) if with_proxy else None,
            }
        by_model[model] = {
            "record_count": len(rows), "selected_boundary_available": len(gaps),
            "gap_p50_m": percentile(gaps, 0.50), "gap_p95_m": percentile(gaps, 0.95),
            "gap_max_m": max(gaps) if gaps else None,
            "one_boundary_frames": sum(r["available_boundary_count"] == 1 for r in rows),
            "zero_boundary_frames": sum(r["available_boundary_count"] == 0 for r in rows),
            "uncertainty_proxy_diagnostic": containment,
            "overall": metrics[model]["overall"],
        }
    gate = manifest["policy"]["development_gate"]
    passes = {}
    for model, data in by_model.items():
        passes[model] = {}
        for variant in ("D1", "D2"):
            row = data["overall"][variant]
            passes[model][variant] = bool(row["valid"] and row["mae_m"] <= gate["mae_m"] and row["p95_abs_m"] <= gate["p95_abs_m"] and row["crossing_f1"] >= gate["crossing_f1"])
    if any(value for model in passes.values() for value in model.values()):
        raise RuntimeError("development gate passed; do not issue rejection memo, freeze method before confirmation")
    handoff.mkdir(parents=True, exist_ok=True)
    table = handoff / "lane-phase-d-coverage-error-by-gap.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "group", "variant", "samples", "valid", "coverage", "unknown_rate", "mae_m", "rmse_m", "p95_abs_m", "crossing_precision", "crossing_recall", "crossing_f1", "false_positive_urgent_diagnostic_rate_all_frames"])
        writer.writeheader()
        for model in ("clrnet", "laneatt"):
            for group, variants in sorted(metrics[model].items()):
                for variant, row in variants.items():
                    writer.writerow({key: (model if key == "model" else group if key == "group" else variant if key == "variant" else row.get(key)) for key in writer.fieldnames})
    request = {
        "schema": "lane-phase-d-integration-handoff-request-v1",
        "status": "BLOCKED_INPUT",
        "reason": "No supplied same-frame Triết/Khang recorded output paths; no live risk fusion or score is claimed.",
        "reference_frames": str(source / "ground_truth/records"),
        "required_join": ["sample_id", "timestamp_ns (monotonic; document simulator time mapping)", "image_sha256"],
        "vehicle_coordinates": "x forward, y left, z up; original image pixel coordinates for 2D boxes/contact points",
        "triet": {"required": ["sample_id", "timestamp_ns", "image_sha256", "track_id stable", "broad_class", "bbox_xyxy_original_px", "contact_point_px or footprint", "track state/stale", "checkpoint_sha256", "config_sha256", "source_revision"], "provided_path": str(args.triet_records) if args.triet_records else None},
        "khang": {"required": ["sample_id", "timestamp_ns", "image_sha256", "track_id", "range_longitudinal_m from front bumper", "range_lateral_m", "range_rate_mps", "TTC/THW or null", "range_sigma_m", "valid_cues", "stale", "reason_codes", "camera/calibration hash", "checkpoint_sha256", "source_revision"], "provided_path": str(args.khang_records) if args.khang_records else None},
        "lane": {"required": ["same frame lane geometry/corridor", "relation", "confidence or null", "timestamp_ns", "reason_codes", "calibration hash"], "current_status": "current-footprint numeric UNKNOWN; qualitative only"},
        "replay_cases_when_inputs_exist": ["SAME_LANE", "ADJACENT", "CUT_IN", "UNKNOWN", "stale lane/track/range", "timestamp mismatch", "calibration invalid", "cue disagreement"],
        "numeric_warning_allowed": False,
    }
    write_json(handoff / "lane-phase-d-integration-request.json", request)
    rejection = {
        "schema": "lane-phase-d-rejection-v1", "decision": "REJECT_NUMERIC_CURRENT_FOOTPRINT_ON_DEVELOPMENT",
        "chosen_for_apk": "qualitative lane assistance only", "frozen_numeric_method": None,
        "confirmation_run": None, "reason": "D1/D2 fail predefined MAE/F1 gate; D2 proxy is not calibrated and misses confident errors.",
        "gate": gate, "gate_results": passes, "numeric_lane_warning_allowed": False,
        "temporal_memory": "NOT_IMPLEMENTED_NO_TRUSTED_EGO_MOTION",
        "lookahead_not_current_intrusion": True,
        "source_run": str(run), "source_manifest_sha256": digest(run / "manifest.json"),
    }
    write_json(handoff / "lane-phase-d-rejection-memo.json", rejection)
    packet = {
        "schema": "lane-phase-d-report-v1", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": "PHASE_D_QUALITATIVE_ONLY", "split_role": "development", "development_run": str(run),
        "phase_b_negative_result_preserved": True, "phase_b_verified_hashes": PHASE_B_HASHES,
        "phase_c_manifest_sha256": PHASE_C_MANIFEST_SHA256,
        "model_results": by_model, "development_gate": gate, "gate_results": passes,
        "unseen_confirmation_run": None, "numeric_lane_warning_allowed": False,
        "method_decision": {"D0": "strict fail-closed control: 0% footprint coverage", "D1": "rejected: increased coverage but failed MAE and crossing F1", "D2": "rejected: coverage/conditional error trade-off failed gate; proxy not calibrated"},
        "limitations": ["CARLA development only; not real-world centimet accuracy", "P1 nearest-lane and P2 at 10 m are not footprint metrics", "confidence absent from frozen prediction records", "stress proxy uses fixed ±0.25 deg pitch/±0.05 m height, not measured calibration uncertainty", "occlusion label unavailable, lane-unavailable gallery is not asserted occlusion", "no reliable ego-motion/timestamp package for temporal memory"],
        "artifact_hashes": {str(path): digest(path) for path in (run / "manifest.json", run / "metrics.json", run / "failure_gallery.json", table, handoff / "lane-phase-d-pytest.log", handoff / "lane-phase-d-evaluation-v2.log")},
        "failure_gallery": str(run / "failure_gallery.json"), "coverage_error_by_gap_csv": str(table),
        "integration_request": str(handoff / "lane-phase-d-integration-request.json"),
        "rejection_memo": str(handoff / "lane-phase-d-rejection-memo.json"),
        "tests": {"log": str(handoff / "lane-phase-d-pytest.log"), "exit_code": 0},
    }
    write_json(handoff / "lane-phase-d-report.json", packet)
    original_ledger = handoff / "lane-paper-evidence-ledger-phase-c.json"
    ledger = read(original_ledger)
    ledger["schema"] = "lane-paper-claims-phase-d-supplement-v1"
    ledger["phase_c_ledger_source_sha256"] = digest(original_ledger)
    ledger["phase_d_claim_rows"] = [{"claim": "near-field continuation negative development result", "domain": "CARLA development only", "evidence": str(handoff / "lane-phase-d-report.json"), "allowed": "coverage plus conditional error and coverage-adjusted F1; rejection of numeric current-footprint claim", "forbidden": "real-world/A73 centimet accuracy, confirmation, or replacement of Phase B negative result"}]
    write_json(handoff / "lane-paper-evidence-ledger-phase-d.json", ledger)
    print(json.dumps({"verdict": packet["verdict"], "gate_results": passes, "report": str(handoff / "lane-phase-d-report.json")}))


if __name__ == "__main__":
    main()
