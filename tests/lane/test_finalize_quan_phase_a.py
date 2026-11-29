import json
import os
from pathlib import Path

import pytest

from scripts.finalize_quan_phase_a import summarize


def test_missing_evidence_is_incomplete(tmp_path: Path) -> None:
    result = summarize(tmp_path / "core", tmp_path / "evidence", tmp_path / "pytest.log", tmp_path)
    assert result["status"] == "incomplete"
    assert "missing:gallery" in result["blockers"]
    assert "missing:replay" in result["blockers"]


@pytest.mark.skipif(not os.environ.get("ADAS_QUAN_ARTIFACT_ROOT"), reason="requires frozen external Lane artifacts")
def test_frozen_phase_a_status_is_hash_checked() -> None:
    artifact_root = Path(os.environ["ADAS_QUAN_ARTIFACT_ROOT"])
    phase = artifact_root / "lane" / "phase_a"
    core = phase / "phase_a_20260930_software_ready_v2"
    evidence = phase / "phase_a_20260930_software_ready_v1"
    if not core.is_dir() or not evidence.is_dir():
        pytest.skip("Phase A frozen evidence not present")
    result = summarize(core, evidence, evidence / "full_python_pytest.log", Path(__file__).resolve().parents[2])
    assert result["status"] == "software_ready_external_gates_pending"
    assert not result["blockers"]
    assert result["files"]["gallery"]["verified"]
    assert result["files"]["replay"]["verified"]
    assert result["files"]["legal"]["verified"]
    assert result["test_used_for_selection"] is False
    assert json.loads((core / "desktop_decision.json").read_text(encoding="utf-8"))["roles"]["android_balanced"]["decision"] == "pending_device_timing"
