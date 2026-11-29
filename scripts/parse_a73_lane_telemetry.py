from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = "a73-lane-runtime-telemetry-v1"
CAMERA_CONTRACT_SCHEMA = "a73-camera-contract-v1"
CAMERA_CONTRACT_FIELDS = (
    "camera_id",
    "image_width",
    "image_height",
    "analysis_rotation_degrees",
    "stabilization_mode",
    "crop_left",
    "crop_top",
    "crop_right",
    "crop_bottom",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_summaries(path: Path) -> list[dict[str, Any]]:
    summaries = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        marker = line.find("{")
        if marker < 0:
            continue
        try:
            payload = json.loads(line[marker:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("schema") == SCHEMA:
            summaries.append(payload)
    return summaries


def parse_camera_contracts(path: Path) -> list[dict[str, Any]]:
    contracts = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        marker = line.find("{")
        if marker < 0:
            continue
        try:
            payload = json.loads(line[marker:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("schema") == CAMERA_CONTRACT_SCHEMA:
            contracts.append(payload)
    return contracts


def build_report(
    path: Path,
    expected_duration_seconds: int,
    calibration_profile: Path | None = None,
) -> dict[str, Any]:
    summaries = parse_summaries(path)
    camera_contracts = parse_camera_contracts(path)
    camera_contract = camera_contracts[-1] if camera_contracts else None
    calibration = None
    camera_mismatches: dict[str, dict[str, Any]] = {}
    if calibration_profile is not None:
        calibration = json.loads(calibration_profile.read_text(encoding="utf-8-sig"))
        if camera_contract is None:
            camera_mismatches["camera_contract"] = {"expected": "present", "observed": "missing"}
        else:
            for field in CAMERA_CONTRACT_FIELDS:
                expected = calibration.get(field)
                observed = camera_contract.get(field)
                if expected != observed:
                    camera_mismatches[field] = {"expected": expected, "observed": observed}
    camera_contract_matches = calibration_profile is None or not camera_mismatches
    latest = max(summaries, key=lambda item: (float(item.get("duration_seconds", 0)), int(item.get("end_timestamp_ns", 0))), default=None)
    duration = float(latest.get("duration_seconds", 0)) if latest else 0.0
    success = int(latest.get("success_count", 0)) if latest else 0
    failures = int(latest.get("failure_count", 0)) if latest else 0
    p95 = latest.get("p95_total_ms") if latest else None
    complete = bool(
        latest
        and duration >= expected_duration_seconds
        and success > 0
        and failures == 0
        and isinstance(p95, (int, float))
        and camera_contract_matches
    )
    smoke = bool(
        latest
        and success > 0
        and failures == 0
        and isinstance(p95, (int, float))
        and camera_contract_matches
    )
    return {
        "schema": "quan-a73-lane-run-report-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "pass" if complete else "smoke_pass" if smoke else "failed",
        "expected_duration_seconds": expected_duration_seconds,
        "logcat": str(path.resolve()),
        "logcat_sha256": _sha256(path),
        "telemetry_records": len(summaries),
        "latest": latest,
        "camera_contract_records": len(camera_contracts),
        "camera_contract": camera_contract,
        "camera_contract_mismatches": camera_mismatches,
        "calibration_profile": str(calibration_profile.resolve()) if calibration_profile else None,
        "calibration_profile_sha256": _sha256(calibration_profile) if calibration_profile else None,
        "gates": {
            "duration": duration >= expected_duration_seconds,
            "successful_outputs": success > 0,
            "zero_runtime_failures": failures == 0,
            "p95_available": isinstance(p95, (int, float)),
            "camera_contract_matches_profile": camera_contract_matches,
        },
        "claim_scope": "Samsung A73 runtime behavior; no real-world centimetre accuracy claim",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Parse structured Samsung A73 lane runtime telemetry.")
    parser.add_argument("--logcat", type=Path, required=True)
    parser.add_argument("--expected-duration-seconds", type=int, required=True)
    parser.add_argument("--calibration-profile", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(args.logcat, args.expected_duration_seconds, args.calibration_profile)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(args.output)}, indent=2))
    return 0 if report["status"] in {"pass", "smoke_pass"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
