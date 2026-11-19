"""Audit frozen Lane evidence for the Desktop-only Phase A handoff.

This command never trains, runs inference, changes a source artifact, or promotes
an Android/physical/legal claim. Output files are created only in a new run dir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROLES = {"desktop_accuracy": "clrnet", "android_balanced": "laneatt", "fallback": "ufld"}
SOURCE_FILES = {
    "comparison": "comparison/validation_review1/lane_model_comparison.json",
    "confirmation_csv": "comparison/validation_review1/lane_confirmation_runs.csv",
    "completion_audit": "comparison/validation_review1/completion_audit.json",
    "step_a": "step_a/20260928/step_a_audit.json",
    "deployment": "step_b/20260928/deployment_manifest.json",
    "step_c": "step_c/20260928/step_c_software_audit.json",
    "step_d": "step_d/20260928/step_d_software_audit.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"JSON object required: {path}")
    return result


def audit(artifact_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return inventory and decision; every assertion is backed by a file/hash."""
    lane_root = artifact_root / "artifacts" / "lane"
    inventory: dict[str, Any] = {"schema": "quan-phase-a-source-inventory-v1", "files": {}, "checks": {}, "blockers": []}
    checks: dict[str, bool] = inventory["checks"]
    blockers: list[str] = inventory["blockers"]

    def check(name: str, condition: bool) -> None:
        checks[name] = bool(condition)
        if not condition:
            blockers.append(name)

    def file(name: str, path: str | Path, expected: str | None = None) -> bool:
        target = Path(path)
        exists = target.is_file()
        actual = sha256(target) if exists else None
        matched = exists and (expected is None or actual == expected.lower())
        inventory["files"][name] = {
            "path": str(target), "sha256": actual, "expected_sha256": expected,
            "size_bytes": target.stat().st_size if exists else None, "verified": matched,
        }
        check(f"file:{name}", matched)
        return matched

    source = {name: lane_root / relative for name, relative in SOURCE_FILES.items()}
    for name, path in source.items():
        file(name, path)
    if not all(source[name].is_file() for name in SOURCE_FILES):
        return inventory, {"schema": "quan-phase-a-decision-v1", "status": "incomplete", "roles": {}, "blockers": blockers}

    comparison, completion, step_a, deployment, step_c, step_d = (
        load_json(source[name]) for name in ("comparison", "completion_audit", "step_a", "deployment", "step_c", "step_d")
    )
    check("six_screening_baselines", len(comparison.get("seed17_screening", [])) == 6 and
          len({r.get("model_id") for r in comparison.get("seed17_screening", [])}) == 6)
    check("confirmation_six_runs", len(comparison.get("confirmation_runs", [])) == 6)
    check("comparison_validation_only", comparison.get("selection_split") == "validation" and
          comparison.get("test_used_for_selection") is False)
    check("comparison_completion_pass", completion.get("status") == "PASS" and
          all(completion.get("checks", {}).values()) and len(completion.get("checks", {})) >= 9)
    check("step_a_software_pass", step_a.get("software_gate_pass") is True and
          step_a.get("claim_scope") == "software_contract_only" and
          step_a.get("physical_a73_measurement") == "pending")
    check("deployment_validation_only", deployment.get("selection_split") == "validation" and
          deployment.get("test_used_for_selection") is False)
    check("android_pending", deployment.get("status") == "blocked_a73_timing" and
          deployment.get("a73_timing") is None)

    ego = step_a.get("ego_path", {})
    ego_ok = file("qu09", ego.get("path", ""), ego.get("sha256")) if ego.get("path") else False
    qu09 = load_json(Path(ego["path"])) if ego_ok else {}
    check("qu09_complete", ego_ok and ego.get("status") == "complete" and
          qu09.get("status") == "complete" and len(qu09.get("runs", [])) == 6 and
          all(r.get("summary", {}).get("coverage", {}).get("observed") == 9675 for r in qu09.get("runs", [])) and
          qu09.get("metric_accuracy_claimed") is False and qu09.get("selection_split") == "validation" and
          qu09.get("comparison_sha256") == inventory["files"]["comparison"]["sha256"])

    roles: dict[str, Any] = {}
    for role_name, model in ROLES.items():
        role = deployment.get("roles", {}).get(role_name, {})
        export_ref = step_a.get("exports", {}).get(model, {})
        validation_ref = step_a.get("onnx_validation", {}).get(model, {})
        export_ok = file(f"{model}:export_report", export_ref.get("path", ""), export_ref.get("sha256")) if export_ref.get("path") else False
        validation_ok = file(f"{model}:validation_report", validation_ref.get("path", ""), validation_ref.get("sha256")) if validation_ref.get("path") else False
        export = load_json(Path(export_ref["path"])) if export_ok else {}
        validation = load_json(Path(validation_ref["path"])) if validation_ok else {}
        for kind, path_field, hash_field in (("checkpoint", "checkpoint", "checkpoint_sha256"),
                                             ("config", "config", "config_sha256"),
                                             ("onnx", "onnx", "onnx_sha256")):
            if role.get(path_field) and role.get(hash_field):
                file(f"{model}:{kind}", role[path_field], role[hash_field])
            else:
                check(f"file:{model}:{kind}", False)
        coverage = validation.get("coverage", {})
        parity = validation.get("f1_delta_gate", {})
        check(f"{model}:export_valid", export_ok and export.get("status") == "success" and
              export_ref.get("status") == "success" and
              role.get("export_report_sha256") == export_ref.get("sha256") and
              export.get("checkpoint_sha256") == role.get("checkpoint_sha256") and
              export.get("config_sha256") == role.get("config_sha256") and
              export.get("export", {}).get("onnx_sha256") == role.get("onnx_sha256") and
              export.get("parity", {}).get("all_decoded_outputs_match") is True and
              export.get("parity", {}).get("all_raw_outputs_close") is True and
              export.get("source_revision") == role.get("source_revision") and
              [f.get("decoded_lanes_sha256") for f in export.get("fixtures", [])] ==
              role.get("coordinate_fixture_hashes") and
              export.get("preprocess_decoder_contract") == role.get("preprocess_decoder_contract"))
        check(f"{model}:validation_valid", validation_ok and validation.get("status") == "pass" and
              validation_ref.get("status") == "pass" and
              role.get("validation_report_sha256") == validation_ref.get("sha256") and
              validation.get("selection_split") == "validation" and
              validation.get("test_used_for_selection") is False and
              coverage.get("expected") == coverage.get("observed") == 9675 and
              parity.get("pass") is True and
              parity.get("max_absolute_delta_percentage_point") == 0.5 and
              abs(parity.get("delta_percentage_point", 999)) <= 0.5 and
              validation.get("onnx_sha256") == role.get("onnx_sha256") and
              validation.get("export_report_sha256") == export_ref.get("sha256") and
              validation.get("seed") == role.get("seed") and
              validation.get("metrics", {}).get("f_measure") == role.get("onnx_validation_f1") and
              validation.get("preprocess_decoder_contract") == role.get("preprocess_decoder_contract"))
        check(f"{model}:role_decision", role.get("model") == model and
              role.get("decision") == ("pending_device_timing" if role_name == "android_balanced" else "frozen") and
              bool(role.get("source_revision")) and isinstance(role.get("seed"), int) and
              len(role.get("coordinate_fixture_hashes", [])) >= 5 and
              role.get("validation_coverage") == 9675)
        roles[role_name] = {
            "model": model, "model_id": role.get("model_id"), "decision": role.get("decision"),
            "seed": role.get("seed"), "source_revision": role.get("source_revision"),
            "checkpoint": role.get("checkpoint"), "checkpoint_sha256": role.get("checkpoint_sha256"),
            "config": role.get("config"), "config_sha256": role.get("config_sha256"),
            "onnx": role.get("onnx"), "onnx_sha256": role.get("onnx_sha256"),
            "preprocess_decoder_contract": role.get("preprocess_decoder_contract"),
            "validation_coverage": coverage, "f1_delta_percentage_point": parity.get("delta_percentage_point"),
            "claim_scope": "desktop_export_and_validation_only" if role_name != "android_balanced" else "android_candidate_no_device_timing",
            "evidence": {"export_report": export_ref, "validation_report": validation_ref},
        }

    replay_ref = step_c.get("replay", {})
    replay_ok = file("recorded_replay", replay_ref.get("path", ""), replay_ref.get("sha256")) if replay_ref.get("path") else False
    replay = load_json(Path(replay_ref["path"])) if replay_ok else {}
    check("recorded_replay_software_only", replay_ok and step_c.get("recorded_replay_pass") is True and
          step_c.get("live_path_pass") is False and replay_ref.get("frame_count") == 30 and
          replay_ref.get("projection_profile_kind") == "software_fixture" and
          replay_ref.get("provenance_validated") is True and replay.get("status") == "recorded_replay_pass")
    check("step_c_refs_step_a", step_c.get("step_a_audit", {}).get("sha256") == inventory["files"]["step_a"]["sha256"] and
          step_c.get("deployment_manifest", {}).get("sha256") == inventory["files"]["deployment"]["sha256"])
    check("step_d_software_not_physical", step_d.get("software_gate_pass") is True and
          step_d.get("feature_freeze_signed") is False and step_d.get("physical_a73_stability") == "pending")
    decision = {
        "schema": "quan-phase-a-decision-v1", "status": "pass" if not blockers else "incomplete",
        "selection_basis": "frozen_validation_only", "test_used_for_selection": False,
        "desktop_accuracy": "CLRNet-R18", "android_balanced": "LaneATT-R18 candidate; A73 timing pending",
        "fallback": "UFLD-R18", "roles": roles, "blockers": blockers,
        "claims": {"culane": "frozen_validation_and_existing_test_evidence_only",
                   "desktop": "ONNX_export_parity_and_9675_frame_validation",
                   "recorded_replay": "30_frame_software_projection_not_centimetre_accuracy",
                   "android": "candidate_only_no_A73_timing", "physical_calibration": "pending"},
    }
    return inventory, decision


def write_new(path: Path, value: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=Path(os.environ.get("ADAS_QUAN_ARTIFACT_ROOT", "")))
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if not args.artifact_root.is_dir() or args.artifact_root == Path("."):
        parser.error("--artifact-root/ADAS_QUAN_ARTIFACT_ROOT must be an existing directory")
    args.output_root.mkdir(parents=True, exist_ok=True)
    inventory, decision = audit(args.artifact_root)
    inventory["generated_at"] = datetime.now(timezone.utc).isoformat()
    write_new(args.output_root / "source_inventory.json", inventory)
    write_new(args.output_root / "desktop_decision.json", decision)
    print(json.dumps({"status": decision["status"], "checks": len(inventory["checks"]),
                      "blockers": inventory["blockers"], "output_root": str(args.output_root)}, ensure_ascii=False))
    return 0 if decision["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
