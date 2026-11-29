"""Visible-row paint assessment must not penalize unsprayed dashed gaps."""

import numpy as np
import pytest

from scripts.evaluate_quan_visible_paint import assess_lane, classify_side
from scripts.run_quan_visible_paint_audit import _prediction_lanes
from scripts.run_quan_visible_paint_audit import _load_locked_sources


def _mask() -> np.ndarray:
    mask = np.zeros((100, 100), dtype=bool)
    mask[[30, 31, 32, 50, 51, 52, 70, 71, 72], 25] = True
    return mask


def test_dashed_gap_is_reported_not_counted_as_miss() -> None:
    result = assess_lane([[25, 25], [25, 80]], _mask(), max_distance_px=2,
                         min_visible_overlap_rows=5, min_paint_row_recall=0.5,
                         min_conditional_alignment=0.8)
    assert result["paint_visible_rows"] == 9
    assert result["aligned_visible_rows"] == 9
    assert result["paint_row_recall"] == 1.0
    assert result["conditional_alignment"] == 1.0
    assert result["extrapolation_gap_rows"] > 0
    assert result["matched"] is True


def test_no_extrapolation_into_uncovered_paint_rows() -> None:
    result = assess_lane([[25, 45], [25, 60]], _mask(), max_distance_px=2,
                         min_visible_overlap_rows=5, min_paint_row_recall=0.5,
                         min_conditional_alignment=0.8)
    assert result["prediction_covered_visible_rows"] == 3
    assert result["matched"] is False


def test_shifted_lane_and_empty_mask_fail_closed() -> None:
    shifted = assess_lane([[90, 25], [90, 80]], _mask(), max_distance_px=2,
                          min_visible_overlap_rows=5, min_paint_row_recall=0.5,
                          min_conditional_alignment=0.8)
    assert shifted["matched"] is False
    empty = assess_lane([[25, 25], [25, 80]], np.zeros((100, 100), dtype=bool),
                        max_distance_px=2, min_visible_overlap_rows=5,
                        min_paint_row_recall=0.5, min_conditional_alignment=0.8)
    assert empty["paint_row_recall"] is None
    assert empty["matched"] is False


def test_ambiguous_double_side_abstains() -> None:
    result = classify_side([[25, 25], [25, 80]], _mask(), _mask(),
                           max_distance_px=2, min_visible_overlap_rows=5,
                           min_paint_row_recall=0.5, min_conditional_alignment=0.8)
    assert result["matched_side"] == "unknown"
    assert result["reason_code"] == "AMBIGUOUS_BOTH_SIDES"


def test_out_of_bounds_or_nonfinite_prediction_rejected() -> None:
    with pytest.raises(ValueError, match="outside image"):
        assess_lane([[100, 25], [100, 80]], _mask(), max_distance_px=2,
                    min_visible_overlap_rows=5, min_paint_row_recall=0.5,
                    min_conditional_alignment=0.8)
    with pytest.raises(ValueError, match="invalid point"):
        assess_lane([[float("nan"), 25], [25, 80]], _mask(), max_distance_px=2,
                    min_visible_overlap_rows=5, min_paint_row_recall=0.5,
                    min_conditional_alignment=0.8)


def test_legacy_frozen_record_without_warning_field_remains_source_bound() -> None:
    source = {"sample_id": "sample_0", "frame_index": 0,
              "timestamp_ns": 123, "files": {"sample_0_rgb.png": "a" * 64}}
    record = {"sample_id": "sample_0", "frame_index": 0,
              "timestamp_ns": 123, "image_sha256": "a" * 64,
              "pixel_lanes": [[[5, 5], [5, 10]]]}
    assert _prediction_lanes("clrnet-r18", record, source) == record["pixel_lanes"]
    record["warning_enabled"] = True
    with pytest.raises(RuntimeError, match="prediction/source"):
        _prediction_lanes("clrnet-r18", record, source)
    record["warning_enabled"] = False
    record["timestamp_ns"] = 124
    with pytest.raises(RuntimeError, match="prediction/source"):
        _prediction_lanes("clrnet-r18", record, source)


def test_q0_source_hash_mismatch_aborts_before_scoring(tmp_path) -> None:
    import json

    source = tmp_path / "source.json"
    source.write_text("{}", encoding="utf-8")
    lock = tmp_path / "q0.json"
    lock.write_text(json.dumps({
        "schema": "quan-lane-q0-visible-paint-protocol-v1",
        "status": "SOURCE_AND_METRIC_PROTOCOL_LOCKED",
        "development": "Town04 right__cross 30 frames",
        "sources": {"capture": {"path": str(source), "sha256": "0" * 64}},
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="source hash mismatch"):
        _load_locked_sources(lock)
