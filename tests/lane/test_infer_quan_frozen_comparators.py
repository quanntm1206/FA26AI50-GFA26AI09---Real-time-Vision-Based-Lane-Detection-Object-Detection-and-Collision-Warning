"""Frozen comparator inference must preserve RGB-only and pixel bounds scope."""

import pytest

from scripts.infer_quan_frozen_comparators import inspect_pixel_lanes, select_rgb_records


def test_coordinate_inspection_preserves_invalidity_not_clipping() -> None:
    good = inspect_pixel_lanes([[[10, 20], [20, 30]]], width=1640, height=590)
    assert good == {"status": "IN_BOUNDS", "point_count": 2, "invalid_point_count": 0}
    bad = inspect_pixel_lanes([[[10, 20], [-1, 30]]], width=1640, height=590)
    assert bad["status"] == "OUT_OF_BOUNDS"
    assert bad["invalid_point_count"] == 1


def test_nonfinite_coordinate_rejected() -> None:
    with pytest.raises(ValueError, match="nonfinite"):
        inspect_pixel_lanes([[[float("nan"), 20]]], width=1640, height=590)


def test_rgb_selector_excludes_oracle_channels(tmp_path) -> None:
    capture = {"schema": "quan-carla-roadline-depth-dynamic-v1",
               "status": "CAPTURE_COMPLETE", "map": "Carla/Maps/Town04_Opt",
               "frame_count": 1, "warning_enabled": False,
               "rows": [{"sample_id": "right__cross__000", "frame_index": 0,
                         "timestamp_ns": 123, "camera_inverse_matrix": "ORACLE_SENTINEL",
                         "files": {"right__cross__000_rgb.png": "a" * 64}}]}
    rows = select_rgb_records(capture, tmp_path)
    assert "ORACLE_SENTINEL" not in str(rows)
