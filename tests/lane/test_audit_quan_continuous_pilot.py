"""R0 diagnostic must not convert simulator metadata into human ground truth."""

from __future__ import annotations

import hashlib
import json

import pytest

from scripts.audit_quan_continuous_pilot import audit_records, load_frozen_records


def _row(sample: str, *, truth: float | None, side: str = "left", style: str = "unknown") -> dict:
    return {
        "sample_id": sample, "episode_id": "curve__left__cross__s201", "frame_index": int(sample[-1]),
        "timestamp_ns": int(sample[-1]) * 100_000_000, "scenario": "curve", "side": side,
        "maneuver": "cross", "seed": 201, "image_path": f"/frozen/{sample}.png",
        "image_sha256": "a" * 64, "ground_truth_signed_intrusion_m": truth,
        "numeric": {"strict_observed": None, "quadratic_D1": None, "oracle_pose_memory": None},
        "early_scores": {"one_frame": None, "causal_trend": None},
        "marking_metadata": {"style": "dashed", "color": "yellow", "multiplicity": "single"},
        "style_prediction": {"style": style, "color": "white", "temporal_style": style,
                             "multiplicity": "unknown", "ego_relation": side + "_boundary",
                             "reason_codes": []},
        "legal_decision": "not_evaluated", "reason_codes": ["SELECTED_BOUNDARY_UNAVAILABLE"],
    }


def test_audit_keeps_gt_null_and_metadata_disagreement_separate() -> None:
    rows = [_row("frame0", truth=None), _row("frame1", truth=0.1, style="solid")]
    rows[0]["numeric"]["oracle_pose_memory"] = 0.2
    result = audit_records(rows, max_cases_per_stratum=2)
    assert result["summary"]["gt_invalid"] == 1
    assert result["summary"]["numeric_valid"]["oracle_pose_memory"] == 0
    assert result["summary"]["numeric_output_non_null_all_frames"]["oracle_pose_memory"] == 1
    assert result["summary"]["style_metadata_agreement_proxy"] == 0
    assert result["summary"]["human_verified"] is False
    assert result["summary"]["legal_evaluated"] == 0
    assert result["rows"][0]["gt_status"] == "invalid"
    assert result["rows"][0]["style_label_status"] == "simulator_proxy_only"
    assert result["rows"][0]["detector_cause"] == "not_determined"
    assert result["rows"][0]["boundary_selected"] is False
    assert result["rows"][1]["boundary_selected"] is False


def test_audit_selection_is_deterministic_and_caps_each_stratum() -> None:
    rows = [_row(f"frame{i}", truth=None) for i in range(5)]
    a = audit_records(rows, max_cases_per_stratum=2)
    b = audit_records(list(reversed(rows)), max_cases_per_stratum=2)
    assert a["case_index"] == b["case_index"]
    assert sum(c["category"] == "gt_invalid" for c in a["case_index"]) == 2


def test_load_frozen_records_rejects_hash_mismatch_and_duplicate(tmp_path) -> None:
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(_row("frame0", truth=None)) + "\n", encoding="utf-8")
    summary = {"records_sha256": "bad", "sample_count": 1, "ground_truth_invalid_frames": 1}
    with pytest.raises(RuntimeError, match="hash mismatch"):
        load_frozen_records(path, summary)
    summary["records_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(load_frozen_records(path, summary)) == 1
    path.write_text(path.read_text() * 2, encoding="utf-8")
    summary.update(records_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), sample_count=2,
                   ground_truth_invalid_frames=2)
    with pytest.raises(RuntimeError, match="duplicate sample_id"):
        load_frozen_records(path, summary)
