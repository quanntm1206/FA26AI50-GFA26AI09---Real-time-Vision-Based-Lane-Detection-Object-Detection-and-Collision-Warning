"""Paired CARLA paint capture is usable only after fail-closed provenance checks."""

import hashlib
import json

import numpy as np
from PIL import Image
import pytest

from scripts.capture_quan_carla_roadline_dynamic import summarize_mask_depth
from scripts.validate_quan_carla_roadline_dynamic import validate_capture


def _fixture(tmp_path):
    rgb = tmp_path / "right__cross__000_rgb.png"
    mask_path = tmp_path / "right__cross__000_roadline_mask.png"
    depth_path = tmp_path / "right__cross__000_depth.npz"
    Image.fromarray(np.zeros((3, 4, 3), dtype=np.uint8)).save(rgb)
    mask = np.zeros((3, 4), dtype=np.uint8)
    mask[2, 3] = 255
    Image.fromarray(mask).save(mask_path)
    depth = np.ones((3, 4), dtype=np.float32) * 4
    np.savez_compressed(depth_path, depth_m=depth)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in (rgb, mask_path, depth_path)}
    row = {"sample_id": "right__cross__000", "frame_index": 0,
           "carla_frame": 100, "timestamp_ns": 100_000_000,
           "camera_inverse_matrix": np.eye(4).tolist(),
           "files": files, **summarize_mask_depth(mask.astype(bool), depth)}
    report = {"schema": "quan-carla-roadline-depth-dynamic-v1",
              "status": "CAPTURE_COMPLETE", "map": "Carla/Maps/Town04_Opt",
              "carla_version": "0.9.16", "frame_count": 1,
              "image_bytes": sum(p.stat().st_size for p in (rgb, mask_path, depth_path)),
              "camera": {"width": 4, "height": 3, "fov_deg": 90},
              "semantic_tag": {"value": 24, "name": "RoadLine"},
              "warning_enabled": False, "rows": [row]}
    path = tmp_path / "capture_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path, report


def test_valid_capture_is_diagnostic_only(tmp_path) -> None:
    path, _ = _fixture(tmp_path)
    result = validate_capture(path)
    assert result["status"] == "READY_FOR_SIMULATOR_DIAGNOSTIC"
    assert result["physical_ground_truth"] is False
    assert result["frame_count"] == 1


def test_hash_mismatch_fails_closed(tmp_path) -> None:
    path, _ = _fixture(tmp_path)
    (tmp_path / "right__cross__000_rgb.png").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        validate_capture(path)


def test_wrong_map_and_duplicate_identity_fail_closed(tmp_path) -> None:
    path, report = _fixture(tmp_path)
    report["map"] = "Carla/Maps/Town10HD_Opt"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(RuntimeError, match="development map"):
        validate_capture(path)
    report["map"] = "Carla/Maps/Town04_Opt"
    report["rows"].append(dict(report["rows"][0]))
    report["frame_count"] = 2
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(RuntimeError, match="identity|monotonic"):
        validate_capture(path)
