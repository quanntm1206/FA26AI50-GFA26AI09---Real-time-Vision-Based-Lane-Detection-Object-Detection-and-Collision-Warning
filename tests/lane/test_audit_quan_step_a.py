import json
from pathlib import Path

from scripts import audit_quan_step_a


def _write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_step_a_audit_separates_software_pass_from_physical_device_gate(tmp_path: Path) -> None:
    ego = _write_json(tmp_path / "ego.json", {"status": "complete"})
    exports = [
        _write_json(tmp_path / f"export-{model}.json", {"model": model, "status": "success"})
        for model in ("clrnet", "laneatt", "ufld")
    ]
    validations = [
        _write_json(tmp_path / f"validation-{model}.json", {"model": model, "status": "pass"})
        for model in ("clrnet", "laneatt", "ufld")
    ]
    calibration = _write_json(
        tmp_path / "calibration.json",
        {
            "camera_id": "front-camera-example",
            "calibration_method": "REPLACE_WITH_MEASURED_METHOD",
        },
    )
    android_log = tmp_path / "android.log"
    android_log.write_text("BUILD SUCCESSFUL", encoding="utf-8")

    report = audit_quan_step_a.build_audit(
        ego_report=ego,
        export_reports=exports,
        validation_reports=validations,
        calibration_profile=calibration,
        android_test_log=android_log,
    )

    assert report["software_gate_pass"] is True
    assert report["physical_a73_measurement"] == "pending"
    assert report["status"] == "blocked_physical_calibration"
    assert report["camera_contract"]["max_roundtrip_error_px"] < 1e-9

