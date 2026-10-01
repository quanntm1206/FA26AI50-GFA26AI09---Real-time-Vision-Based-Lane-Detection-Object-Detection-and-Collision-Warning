import json
from pathlib import Path

from scripts import extract_a73_camera_contract


def test_build_report_uses_latest_camera_contract(tmp_path: Path) -> None:
    first = {"schema": "a73-camera-contract-v1", "camera_id": "1", "image_width": 640}
    latest = {"schema": "a73-camera-contract-v1", "camera_id": "0", "image_width": 1280}
    log = tmp_path / "camera.log"
    log.write_text(
        "I/ADAS_CAMERA_CONTRACT: " + json.dumps(first) + "\n"
        "I/ADAS_CAMERA_CONTRACT: " + json.dumps(latest) + "\n",
        encoding="utf-8",
    )

    report = extract_a73_camera_contract.build_report(log)

    assert report["status"] == "pass"
    assert report["camera_contract_records"] == 2
    assert report["camera_contract"] == latest
    assert len(report["camera_contract_checksum_sha256"]) == 64


def test_build_report_fails_without_camera_contract(tmp_path: Path) -> None:
    log = tmp_path / "camera.log"
    log.write_text("I/OtherTag: no contract\n", encoding="utf-8")

    report = extract_a73_camera_contract.build_report(log)

    assert report["status"] == "failed"
    assert report["camera_contract"] is None
