from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REQUIRED_ANDROID_SUITES = {
    "com.fa26ai71.adas.calibration.CalibrationProfileTest",
    "com.fa26ai71.adas.core.LatestFrameMailboxTest",
    "com.fa26ai71.adas.core.RangeFusionTest",
    "com.fa26ai71.adas.core.WarningPresentationGateTest",
    "com.fa26ai71.adas.inference.ModelAssetRegistryTest",
    "com.fa26ai71.adas.inference.DeploymentModelManifestTest",
    "com.fa26ai71.adas.inference.UfldLaneRuntimeTest",
    "com.fa26ai71.adas.runtime.LaneRuntimeTelemetryTest",
    "com.fa26ai71.adas.runtime.PipelineFreshnessGateTest",
    "com.fa26ai71.adas.runtime.RuntimeReadinessTest",
    "com.fa26ai71.adas.runtime.ThermalStatusClassifierTest",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_android_suites(root: Path) -> tuple[dict[str, Any], bool]:
    suites = {}
    for path in root.glob("TEST-*.xml"):
        element = ET.parse(path).getroot()
        name = str(element.attrib.get("name", ""))
        if name not in REQUIRED_ANDROID_SUITES:
            continue
        failures = int(element.attrib.get("failures", "0"))
        errors = int(element.attrib.get("errors", "0"))
        suites[name] = {
            "path": str(path.resolve()),
            "sha256": _sha256(path),
            "tests": int(element.attrib.get("tests", "0")),
            "failures": failures,
            "errors": errors,
            "pass": failures == 0 and errors == 0,
        }
    passed = set(suites) == REQUIRED_ANDROID_SUITES and all(item["pass"] for item in suites.values())
    return suites, passed


def build_report(android_results: Path, python_test_log: Path) -> dict[str, Any]:
    suites, android_pass = read_android_suites(android_results)
    python_text = python_test_log.read_text(encoding="utf-8", errors="replace")
    python_pass = "passed" in python_text and "failed" not in python_text
    matrix = {
        "invalid_or_mismatched_calibration": suites.get("com.fa26ai71.adas.calibration.CalibrationProfileTest", {}).get("pass", False),
        "one_or_no_boundary": python_pass,
        "stale_lane_range_track": suites.get("com.fa26ai71.adas.runtime.PipelineFreshnessGateTest", {}).get("pass", False),
        "missing_or_corrupt_model": suites.get("com.fa26ai71.adas.inference.ModelAssetRegistryTest", {}).get("pass", False),
        "cue_disagreement": suites.get("com.fa26ai71.adas.core.RangeFusionTest", {}).get("pass", False),
        "thermal_limited": suites.get("com.fa26ai71.adas.runtime.ThermalStatusClassifierTest", {}).get("pass", False),
        "camera_or_model_interruption_recovery": suites.get("com.fa26ai71.adas.core.LatestFrameMailboxTest", {}).get("pass", False),
        "warning_hysteresis_cooldown_numeric_rate_virtual_30min": suites.get("com.fa26ai71.adas.core.WarningPresentationGateTest", {}).get("pass", False),
        "four_runtime_states": suites.get("com.fa26ai71.adas.runtime.RuntimeReadinessTest", {}).get("pass", False),
    }
    software_pass = android_pass and python_pass and all(matrix.values())
    return {
        "schema": "quan-step-d-audit-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "software_fault_matrix_pass_physical_stability_pending" if software_pass else "incomplete",
        "software_gate_pass": software_pass,
        "fault_matrix": matrix,
        "android_suites": suites,
        "python_test_log": {"path": str(python_test_log.resolve()), "sha256": _sha256(python_test_log), "pass": python_pass},
        "virtual_stability": {
            "duration_minutes": 30,
            "scope": "virtual_timeline_unit_test",
            "pass": matrix["warning_hysteresis_cooldown_numeric_rate_virtual_30min"],
        },
        "physical_a73_stability": "pending",
        "feature_freeze_signed": False,
        "blockers": [
            "PHYSICAL_A73_30_MINUTE_STABILITY_RUN_REQUIRED",
            "LIVE_PIPELINE_RECOVERY_EVIDENCE_REQUIRED",
            "ACCESSIBILITY_SCREENSHOT_OR_VIDEO_EVIDENCE_REQUIRED",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate Quân Step D software fault-injection evidence.")
    parser.add_argument("--android-results", type=Path, required=True)
    parser.add_argument("--python-test-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(args.android_results, args.python_test_log)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(args.output)}, indent=2))
    return 0 if report["software_gate_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
