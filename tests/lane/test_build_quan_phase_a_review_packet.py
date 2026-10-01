"""Fail-closed checks for the independent-agent legal review packet."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from scripts.build_quan_phase_a_review_packet import build_packet


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    source = tmp_path / "source"
    data = tmp_path / "data"
    source.mkdir()
    (data / "images/train").mkdir(parents=True)
    image = data / "images/train/frame.jpg"
    Image.new("RGB", (32, 24), "gray").save(image)
    row = {
        "image_id": "frame", "image_path": "images/train/frame.jpg", "image_sha256": _sha(image),
        "split": "train", "width": 32, "height": 24,
        "annotation_review": {"human_verified": False},
        "markings": [{"marking_id": "mark-1", "boundary_group_id": "group-1", "style": "unknown", "color": "unknown", "review_status": "rejected", "polyline_px": [[1, 1], [2, 2]]}],
        "boundary_groups": [{"boundary_group_id": "group-1", "marking_ids": ["mark-1"], "multiplicity": "unknown", "ego_relation": "other", "direction_role": "unknown"}],
    }
    a = source / "annotator_a.jsonl"
    b = source / "annotator_b.jsonl"
    a.write_text(json.dumps(row) + "\n", encoding="utf-8")
    review_row = dict(row)
    review_row.pop("annotation_review")  # Independent reviewer export has no row-level review metadata.
    b.write_text(json.dumps(review_row) + "\n", encoding="utf-8")
    agreement = {
        "summary": {"primary_frames": 1, "review_frames": 1, "adjudication_items": 1},
        "adjudication_queue": [{"image_id": "frame", "primary_group_id": "group-1", "review_group_id": "group-1", "fields": ["style"], "reason": "semantic_disagreement"}],
        "pass": False,
    }
    report = source / "agent_overlap_agreement.json"
    report.write_text(json.dumps(agreement), encoding="utf-8")
    status = {
        "annotators": {"a": {"output": a.name, "sha256": _sha(a)}, "b": {"output": b.name, "sha256": _sha(b)}},
        "overlap_agreement": {"report": report.name, "report_sha256": _sha(report), "frames": 1, "adjudication_items": 1},
        "human_ground_truth": False, "release_grade": False,
        "schema_validation": {"a": "pass", "b": "pass", "error_count": 0},
    }
    (source / "independent_agent_annotation_status.json").write_text(json.dumps(status), encoding="utf-8")
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"schema": "quan-a73-calibration-protocol-v1", "capture": {"target_valid_views": 20}, "split": {"minimum_calibration_views": 8, "minimum_holdout_views": 2}, "reprojection": {"quality_target_px": 0.5, "hard_gate_px": 1.0}}), encoding="utf-8")
    return source, data, protocol, tmp_path / "output"


def test_packet_is_diagnostic_and_preserves_provenance(tmp_path: Path) -> None:
    source, data, protocol, output = _fixture(tmp_path)
    result = build_packet(source, data, protocol, output, expected_frames=1, expected_disagreements=1)
    assert result["status"] == "software_ready_external_gates_pending"
    assert result["legal"]["L1"] == "provisional"
    assert result["legal"]["L2"] == "incomplete"
    assert result["human_verified"] is False
    assert result["source_root"] == str(source.resolve())
    assert result["source_sha256"]["annotator_a.jsonl"] == _sha(source / "annotator_a.jsonl")
    assert len(result["frames"]) == 1
    assert result["frames"][0]["image_sha256"] == _sha(data / "images/train/frame.jpg")
    assert result["disagreements"][0]["primary"]["style"] == "unknown"
    assert (output / "contacts.html").is_file()
    assert (output / "thumbnails/frame.jpg").is_file()
    checklist = (output / "A73_CAPTURE_CHECKLIST.md").read_text(encoding="utf-8")
    assert "centimetre" in checklist
    assert "-50, -30, -20, -10, -5, 0, 5, 10, 20, 30, 50 cm" in checklist
    assert "P95 absolute error <=10 cm" in checklist


def test_hash_mismatch_fails_before_writing(tmp_path: Path) -> None:
    source, data, protocol, output = _fixture(tmp_path)
    with (source / "annotator_b.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        build_packet(source, data, protocol, output, expected_frames=1, expected_disagreements=1)
    assert not output.exists()


def test_unverified_and_image_integrity_are_mandatory(tmp_path: Path) -> None:
    source, data, protocol, output = _fixture(tmp_path)
    image = data / "images/train/frame.jpg"
    image.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="image_sha256 mismatch"):
        build_packet(source, data, protocol, output, expected_frames=1, expected_disagreements=1)
    assert not output.exists()


def test_missing_disagreement_group_fails_closed(tmp_path: Path) -> None:
    source, data, protocol, output = _fixture(tmp_path)
    report = source / "agent_overlap_agreement.json"
    agreement = json.loads(report.read_text(encoding="utf-8"))
    agreement["adjudication_queue"][0]["primary_group_id"] = "not-present"
    report.write_text(json.dumps(agreement), encoding="utf-8")
    status_path = source / "independent_agent_annotation_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["overlap_agreement"]["report_sha256"] = _sha(report)
    status_path.write_text(json.dumps(status), encoding="utf-8")
    with pytest.raises(ValueError, match="group"):
        build_packet(source, data, protocol, output, expected_frames=1, expected_disagreements=1)
    assert not output.exists()
