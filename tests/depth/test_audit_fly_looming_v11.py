from __future__ import annotations

import pytest

from scripts.audit_fly_looming_v11 import (
    association_chain_stats,
    bbox_is_clipped,
    pearson_correlation,
)


def test_v11_bbox_clipping_uses_image_dimensions_and_tolerance() -> None:
    assert bbox_is_clipped((0.5, 10.0, 20.0, 30.0), 100, 80, tolerance_px=1.0)
    assert bbox_is_clipped((10.0, 10.0, 99.5, 30.0), 100, 80, tolerance_px=1.0)
    assert not bbox_is_clipped((2.0, 2.0, 98.0, 78.0), 100, 80, tolerance_px=1.0)


def test_v11_association_audit_detects_chain_break_and_time_gap() -> None:
    rows = [
        {
            "scene_token": "scene",
            "instance_token": "track",
            "annotation_token": "a",
            "previous_annotation_token": "",
            "next_annotation_token": "b",
            "timestamp_seconds": 0.0,
        },
        {
            "scene_token": "scene",
            "instance_token": "track",
            "annotation_token": "b",
            "previous_annotation_token": "wrong",
            "next_annotation_token": "c",
            "timestamp_seconds": 0.5,
        },
        {
            "scene_token": "scene",
            "instance_token": "track",
            "annotation_token": "c",
            "previous_annotation_token": "b",
            "next_annotation_token": "",
            "timestamp_seconds": 1.5,
        },
    ]

    stats = association_chain_stats(rows, nominal_max_gap_seconds=0.75)

    assert stats["link_count"] == 2
    assert stats["mismatch_count"] == 1
    assert stats["long_gap_count"] == 1
    assert stats["maximum_gap_seconds"] == pytest.approx(1.0)


def test_v11_pearson_correlation_handles_linear_and_constant_inputs() -> None:
    assert pearson_correlation((1.0, 2.0, 3.0), (2.0, 4.0, 6.0)) == pytest.approx(1.0)
    assert pearson_correlation((1.0, 1.0), (2.0, 3.0)) is None
