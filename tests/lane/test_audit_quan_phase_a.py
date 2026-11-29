import json
from pathlib import Path

import pytest

from scripts.audit_quan_phase_a import SOURCE_FILES, audit, sha256, write_new


def test_sha256_is_content_based(tmp_path: Path) -> None:
    path = tmp_path / "evidence.json"
    path.write_bytes(b"frozen\n")
    original = sha256(path)
    path.write_bytes(b"changed\n")
    assert sha256(path) != original


def test_audit_missing_sources_fails_closed(tmp_path: Path) -> None:
    inventory, decision = audit(tmp_path)
    assert decision["status"] == "incomplete"
    assert len(inventory["files"]) == len(SOURCE_FILES)
    assert "file:comparison" in decision["blockers"]


def test_audit_detects_referenced_hash_mismatch(tmp_path: Path) -> None:
    lane = tmp_path / "artifacts" / "lane"
    for relative in SOURCE_FILES.values():
        path = lane / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    qu09 = tmp_path / "frozen_qu09.json"
    qu09.write_text('{"status":"complete","runs":[]}\n', encoding="utf-8")
    step_a = lane / SOURCE_FILES["step_a"]
    step_a.write_text(json.dumps({"ego_path": {"path": str(qu09), "sha256": "0" * 64}}), encoding="utf-8")
    inventory, decision = audit(tmp_path)
    assert inventory["files"]["qu09"]["verified"] is False
    assert "file:qu09" in decision["blockers"]
    assert decision["status"] == "incomplete"


def test_new_output_does_not_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "decision.json"
    write_new(path, {"status": "incomplete"})
    with pytest.raises(FileExistsError):
        write_new(path, {"status": "pass"})
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "incomplete"
