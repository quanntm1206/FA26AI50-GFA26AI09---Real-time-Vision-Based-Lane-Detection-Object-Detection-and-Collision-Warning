import json
from pathlib import Path

from scripts import parse_a73_lane_telemetry


def test_parser_selects_latest_summary_and_applies_stability_gate(tmp_path: Path) -> None:
    first = {"schema": "a73-lane-runtime-telemetry-v1", "duration_seconds": 10.0, "success_count": 50}
    final = {
        "schema": "a73-lane-runtime-telemetry-v1",
        "duration_seconds": 1801.0,
        "success_count": 14400,
        "failure_count": 0,
        "p95_total_ms": 90.0,
        "output_rate_hz": 7.99,
        "end_timestamp_ns": 2,
    }
    log = tmp_path / "logcat.txt"
    log.write_text(
        "I/ADAS_LANE_METRICS: " + json.dumps(first) + "\n" +
        "I/ADAS_LANE_METRICS: " + json.dumps(final) + "\n",
        encoding="utf-8",
    )

    report = parse_a73_lane_telemetry.build_report(log, expected_duration_seconds=1800)

    assert report["status"] == "pass"
    assert report["latest"]["success_count"] == 14400


def test_report_gates_camera_contract_against_calibration_profile(tmp_path: Path) -> None:
    telemetry = {
        "schema": "a73-lane-runtime-telemetry-v1",
        "duration_seconds": 60.0,
        "success_count": 480,
        "failure_count": 0,
        "p95_total_ms": 90.0,
    }
    contract = {
        "schema": "a73-camera-contract-v1",
        "camera_id": "0",
        "image_width": 1280,
        "image_height": 720,
        "analysis_rotation_degrees": 0,
        "stabilization_mode": "OFF",
        "crop_left": 0,
        "crop_top": 0,
        "crop_right": 1280,
        "crop_bottom": 720,
        "timestamp_source": "SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME",
    }
    profile = {key: value for key, value in contract.items() if key not in {"schema", "timestamp_source"}}
    log = tmp_path / "logcat.txt"
    calibration = tmp_path / "calibration.json"
    log.write_text(
        "I/ADAS_CAMERA_CONTRACT: " + json.dumps(contract) + "\n"
        "I/ADAS_LANE_METRICS: " + json.dumps(telemetry) + "\n",
        encoding="utf-8",
    )
    calibration.write_text(json.dumps(profile), encoding="utf-8")

    report = parse_a73_lane_telemetry.build_report(log, 60, calibration)

    assert report["status"] == "pass"
    assert report["gates"]["camera_contract_matches_profile"] is True
    assert report["camera_contract"]["timestamp_source"] == "SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME"


def test_report_fails_when_camera_contract_does_not_match_profile(tmp_path: Path) -> None:
    telemetry = {
        "schema": "a73-lane-runtime-telemetry-v1",
        "duration_seconds": 60.0,
        "success_count": 480,
        "failure_count": 0,
        "p95_total_ms": 90.0,
    }
    contract = {
        "schema": "a73-camera-contract-v1",
        "camera_id": "1",
        "image_width": 1280,
        "image_height": 720,
        "analysis_rotation_degrees": 0,
        "stabilization_mode": "OFF",
        "crop_left": 0,
        "crop_top": 0,
        "crop_right": 1280,
        "crop_bottom": 720,
    }
    profile = {**contract, "camera_id": "0"}
    log = tmp_path / "logcat.txt"
    calibration = tmp_path / "calibration.json"
    log.write_text(
        "I/ADAS_CAMERA_CONTRACT: " + json.dumps(contract) + "\n"
        "I/ADAS_LANE_METRICS: " + json.dumps(telemetry) + "\n",
        encoding="utf-8",
    )
    calibration.write_text(json.dumps(profile), encoding="utf-8")

    report = parse_a73_lane_telemetry.build_report(log, 60, calibration)

    assert report["status"] == "failed"
    assert report["camera_contract_mismatches"] == {"camera_id": {"expected": "0", "observed": "1"}}

