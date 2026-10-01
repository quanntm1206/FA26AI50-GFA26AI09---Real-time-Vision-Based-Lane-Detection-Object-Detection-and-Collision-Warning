import json
from pathlib import Path

from scripts import audit_quan_step_c


def _write(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_step_c_audit_keeps_synthetic_replay_and_live_path_as_blockers(tmp_path: Path) -> None:
    replay = _write(
        tmp_path / "replay.json",
        {"status": "software_replay_pass", "evidence_domain": "synthetic_contract_fixture", "mismatches": []},
    )
    deployment = _write(
        tmp_path / "deployment.json",
        {"roles": {"desktop_accuracy": {"decision": "frozen"}, "fallback": {"decision": "frozen"}}},
    )
    step_a = _write(tmp_path / "step-a.json", {"physical_a73_measurement": "pending"})
    test_log = tmp_path / "tests.log"
    test_log.write_text("22 passed", encoding="utf-8")

    apk = _write(tmp_path / "apk.json", {"status": "apk_built_device_run_pending"})
    report = audit_quan_step_c.build_report(replay, deployment, step_a, test_log, None, apk)

    assert report["software_gate_pass"] is True
    assert report["status"] == "software_replay_pass_live_pending"
    assert "RECORDED_REPLAY_REQUIRED" in report["blockers"]
    assert "LIVE_DESKTOP_PIPELINE_EVIDENCE_REQUIRED" in report["blockers"]
    assert report["android_lane_apk"]["status"] == "apk_built_device_run_pending"


def test_step_c_audit_rejects_recorded_label_without_validated_provenance(tmp_path: Path) -> None:
    replay = _write(
        tmp_path / "replay.json",
        {
            "status": "recorded_replay_pass",
            "evidence_domain": "recorded_replay",
            "provenance_validated": False,
            "mismatches": [],
        },
    )
    deployment = _write(
        tmp_path / "deployment.json",
        {"roles": {"desktop_accuracy": {"decision": "frozen"}, "fallback": {"decision": "frozen"}}},
    )
    step_a = _write(tmp_path / "step-a.json", {"physical_a73_measurement": "pending"})
    test_log = tmp_path / "tests.log"
    test_log.write_text("22 passed", encoding="utf-8")

    report = audit_quan_step_c.build_report(replay, deployment, step_a, test_log, None, None)

    assert report["recorded_replay_pass"] is False
    assert "RECORDED_REPLAY_REQUIRED" in report["blockers"]
    assert report["replay"]["provenance_validated"] is False

