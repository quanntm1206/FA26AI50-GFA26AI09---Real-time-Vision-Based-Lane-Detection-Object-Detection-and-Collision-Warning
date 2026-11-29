"""Frozen RGB inference adapter must not pass CARLA oracle fields to predictor."""

import pytest

from scripts.infer_quan_rgb_dynamic import select_rgb_records


def _capture():
    return {
        "schema": "quan-carla-roadline-depth-dynamic-v1",
        "status": "CAPTURE_COMPLETE", "map": "Carla/Maps/Town04_Opt",
        "frame_count": 1, "warning_enabled": False,
        "rows": [{"sample_id": "right__cross__000", "frame_index": 0,
                  "timestamp_ns": 123, "camera_inverse_matrix": "ORACLE_SENTINEL",
                  "reference_marking_metadata_not_gt": "ORACLE_SENTINEL",
                  "files": {"right__cross__000_rgb.png": "a" * 64,
                            "right__cross__000_depth.npz": "b" * 64,
                            "right__cross__000_roadline_mask.png": "c" * 64}}],
    }


def test_select_records_exposes_only_rgb_fields(tmp_path) -> None:
    selected = select_rgb_records(_capture(), tmp_path)
    assert selected == [{"sample_id": "right__cross__000", "frame_index": 0,
                         "timestamp_ns": 123,
                         "image_path": tmp_path / "right__cross__000_rgb.png",
                         "image_sha256": "a" * 64}]
    assert "ORACLE_SENTINEL" not in str(selected)


def test_select_records_rejects_holdout_or_missing_rgb(tmp_path) -> None:
    capture = _capture()
    capture["map"] = "Carla/Maps/Town10HD_Opt"
    with pytest.raises(RuntimeError, match="Town04 development"):
        select_rgb_records(capture, tmp_path)
    capture["map"] = "Carla/Maps/Town04_Opt"
    del capture["rows"][0]["files"]["right__cross__000_rgb.png"]
    with pytest.raises(RuntimeError, match="RGB source"):
        select_rgb_records(capture, tmp_path)
