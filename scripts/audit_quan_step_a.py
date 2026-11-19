from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SOURCE = PROJECT_ROOT / "src"
if str(PROJECT_SOURCE) not in sys.path:
    sys.path.insert(0, str(PROJECT_SOURCE))

from adas_baselines.lane.camera_contract import CameraFrameContract


EXPECTED_MODELS = {"clrnet", "laneatt", "ufld"}


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _evidence(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "status": payload.get("status"),
    }


def _model_reports(paths: Sequence[Path], expected_status: str) -> tuple[dict[str, Any], bool]:
    reports: dict[str, Any] = {}
    for path in paths:
        payload = _read_json(path)
        model = str(payload.get("model", ""))
        if model not in EXPECTED_MODELS:
            raise ValueError(f"unexpected or missing model in {path}: {model!r}")
        if model in reports:
            raise ValueError(f"duplicate report for {model}")
        reports[model] = _evidence(path, payload)
    complete = set(reports) == EXPECTED_MODELS and all(
        report["status"] == expected_status for report in reports.values()
    )
    return reports, complete


def _camera_contract_audit() -> dict[str, Any]:
    points = ((100.0, 100.0), (640.0, 360.0), (1200.0, 650.0))
    fixtures = []
    maximum = 0.0
    for rotation in (0, 90, 180, 270):
        contract = CameraFrameContract(
            camera_id="software-contract-fixture",
            source_width=1280,
            source_height=720,
            crop_left=16,
            crop_top=24,
            crop_right=1264,
            crop_bottom=704,
            rotation_degrees=rotation,
            stabilization_mode="OFF",
            timestamp_source="ImageProxy.imageInfo.timestamp",
            model_width=800,
            model_height=320,
        )
        restored = contract.model_to_original(contract.original_to_model(points))
        error = max(
            max(abs(expected[0] - observed[0]), abs(expected[1] - observed[1]))
            for expected, observed in zip(points, restored, strict=True)
        )
        maximum = max(maximum, error)
        fixtures.append(
            {
                "rotation_degrees": rotation,
                "contract_sha256": contract.sha256(),
                "max_roundtrip_error_px": error,
            }
        )
    return {
        "scope": "software_coordinate_contract_only",
        "max_roundtrip_error_px": maximum,
        "fixtures": fixtures,
    }


def build_audit(
    *,
    ego_report: Path,
    export_reports: Sequence[Path],
    validation_reports: Sequence[Path],
    calibration_profile: Path,
    android_test_log: Path,
) -> dict[str, Any]:
    ego_payload = _read_json(ego_report)
    exports, exports_pass = _model_reports(export_reports, "success")
    validations, validations_pass = _model_reports(validation_reports, "pass")
    calibration = _read_json(calibration_profile)
    method = str(calibration.get("calibration_method", ""))
    physical_measured = bool(method and "REPLACE" not in method.upper() and "SYNTHETIC" not in method.upper())
    android_pass = "BUILD SUCCESSFUL" in android_test_log.read_text(encoding="utf-8", errors="replace")
    camera_contract = _camera_contract_audit()
    software_gate_pass = all(
        (
            ego_payload.get("status") == "complete",
            exports_pass,
            validations_pass,
            android_pass,
            camera_contract["max_roundtrip_error_px"] <= 1e-6,
        )
    )
    physical_status = "measured" if physical_measured else "pending"
    return {
        "schema": "quan-step-a-audit-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "pass" if software_gate_pass and physical_measured else (
            "blocked_physical_calibration" if software_gate_pass else "incomplete"
        ),
        "software_gate_pass": software_gate_pass,
        "physical_a73_measurement": physical_status,
        "claim_scope": "software_contract_only" if not physical_measured else "software_and_physical_a73",
        "ego_path": _evidence(ego_report, ego_payload),
        "exports": exports,
        "onnx_validation": validations,
        "camera_contract": camera_contract,
        "android_unit_tests": {
            "path": str(android_test_log.resolve()),
            "sha256": _sha256(android_test_log),
            "pass": android_pass,
        },
        "calibration_profile": {
            "path": str(calibration_profile.resolve()),
            "sha256": _sha256(calibration_profile),
            "camera_id": calibration.get("camera_id"),
            "calibration_method": method,
            "physical_measurement": physical_status,
        },
        "blockers": [] if physical_measured else [
            "PHYSICAL_A73_CALIBRATION_PROFILE_REQUIRED",
            "A73_DEVICE_TIMING_REQUIRED_FOR_ANDROID_BALANCED_FREEZE",
        ],
        "test_used_for_selection": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate Quân Step A evidence without hiding device blockers.")
    parser.add_argument("--ego-report", type=Path, required=True)
    parser.add_argument("--export-report", type=Path, action="append", required=True)
    parser.add_argument("--validation-report", type=Path, action="append", required=True)
    parser.add_argument("--calibration-profile", type=Path, required=True)
    parser.add_argument("--android-test-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_audit(
        ego_report=args.ego_report,
        export_reports=args.export_report,
        validation_reports=args.validation_report,
        calibration_profile=args.calibration_profile,
        android_test_log=args.android_test_log,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(args.output)}, indent=2))
    return 0 if report["software_gate_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
