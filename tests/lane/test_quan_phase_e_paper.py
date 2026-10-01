"""Paper evidence builder must reject absent or mismatched raw sources."""

import hashlib

import pytest

from scripts.build_quan_phase_e_paper import evidence


def test_evidence_binds_exact_sha256(tmp_path) -> None:
    source = tmp_path / "raw.txt"
    source.write_bytes(b"frozen raw evaluator\n")
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    assert evidence(source, expected)["sha256"] == expected
    with pytest.raises(RuntimeError, match="hash mismatch"):
        evidence(source, "0" * 64)
    with pytest.raises(RuntimeError, match="missing"):
        evidence(tmp_path / "missing.txt")
