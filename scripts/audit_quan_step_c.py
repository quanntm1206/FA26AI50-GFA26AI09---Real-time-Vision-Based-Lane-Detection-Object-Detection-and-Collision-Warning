from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evidence(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": _sha256(path)}


def build_report(
    replay_report: Path,
    deployment_manifest: Path,
    step_a_audit: Path,
    python_test_log: Path,
    live_report: Path | None,
    android_apk_report: Path | None,
) -> dict[str, Any]:
    replay = _read(replay_report)
    deployment = _read(deployment_manifest)
    step_a = _read(step_a_audit)
    test_text = python_test_log.read_text(encoding="utf-8", errors="replace")
    tests_pass = "passed" in test_text and "failed" not in test_text
    roles = deployment.get("roles", {})
    frozen_inputs = roles.get("desktop_accuracy", {}).get("decision") == "frozen" and roles.get("fallback", {}).get("decision") == "frozen"
    recorded_domain = replay.get("evidence_domain") == "recorded_replay"
    replay_provenance_valid = not recorded_domain or replay.get("provenance_validated") is True
    replay_pass = (
        replay.get("status") in {"software_replay_pass", "recorded_replay_pass"}
        and not replay.get("mismatches")
        and replay_provenance_valid
    )
    software_gate_pass = bool(tests_pass and frozen_inputs and replay_pass)
    recorded_pass = replay.get("status") == "recorded_replay_pass" and recorded_domain and replay_provenance_valid
    live_payload = _read(live_report) if live_report is not None else None
    apk_payload = _read(android_apk_report) if android_apk_report is not None else None
    live_pass = bool(live_payload and live_payload.get("status") == "pass")
    physical_calibration = step_a.get("physical_a73_measurement") == "measured"
    blockers = []
    if not recorded_pass:
        blockers.append("RECORDED_REPLAY_REQUIRED")
    if not live_pass:
        blockers.append("LIVE_DESKTOP_PIPELINE_EVIDENCE_REQUIRED")
    if not physical_calibration:
        blockers.append("PHYSICAL_A73_CALIBRATION_PROFILE_REQUIRED")
    status = "pass" if software_gate_pass and not blockers else (
        "software_replay_pass_live_pending" if software_gate_pass else "incomplete"
    )
    return {
        "schema": "quan-step-c-audit-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "software_gate_pass": software_gate_pass,
        "recorded_replay_pass": recorded_pass,
        "live_path_pass": live_pass,
        "physical_calibration_available": physical_calibration,
        "replay": {
            **_evidence(replay_report),
            "status": replay.get("status"),
            "evidence_domain": replay.get("evidence_domain"),
            "provenance_validated": replay.get("provenance_validated"),
            "projection_profile_kind": replay.get("projection_profile_kind"),
            "claim_scope": replay.get("claim_scope"),
            "frame_count": replay.get("frame_count"),
            "metric_valid_frame_count": replay.get("metric_valid_frame_count"),
        },
        "deployment_manifest": _evidence(deployment_manifest),
        "step_a_audit": _evidence(step_a_audit),
        "python_test_log": {**_evidence(python_test_log), "pass": tests_pass},
        "live_report": None if live_report is None else {**_evidence(live_report), "status": live_payload.get("status")},
        "android_lane_apk": None if android_apk_report is None else {
            **_evidence(android_apk_report),
            "status": apk_payload.get("status"),
        },
        "blockers": blockers,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate Quân Step C replay/live evidence.")
    parser.add_argument("--replay-report", type=Path, required=True)
    parser.add_argument("--deployment-manifest", type=Path, required=True)
    parser.add_argument("--step-a-audit", type=Path, required=True)
    parser.add_argument("--python-test-log", type=Path, required=True)
    parser.add_argument("--live-report", type=Path)
    parser.add_argument("--android-apk-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(
        args.replay_report,
        args.deployment_manifest,
        args.step_a_audit,
        args.python_test_log,
        args.live_report,
        args.android_apk_report,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(args.output)}, indent=2))
    return 0 if report["software_gate_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
