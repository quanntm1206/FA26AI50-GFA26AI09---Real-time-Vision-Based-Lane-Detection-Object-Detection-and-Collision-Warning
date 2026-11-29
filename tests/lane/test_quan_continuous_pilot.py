from __future__ import annotations

import hashlib
import json

import pytest

from scripts.capture_quan_carla_continuous_pilot import marking, wrap
from scripts.evaluate_quan_continuous_pilot import (
    camera_scan,
    label_future_crossing,
    local_to_world,
    memory_intrusion,
    numeric_metrics,
    select_threshold,
    validate_inference_binding,
    world_to_local,
)


class _EnumValue:
    type = "LaneMarkingType.Broken"
    color = "LaneMarkingColor.Yellow"


def test_marking_taxonomy_and_heading_wrap() -> None:
    assert marking(_EnumValue())["style"] == "dashed"
    assert marking(_EnumValue())["color"] == "yellow"
    assert wrap(3.5) < 0


def test_pose_roundtrip_and_stale_memory_abstains() -> None:
    pose = {"location": [12.0, -3.0, 0.0], "rotation": [0.0, 30.0, 0.0]}
    points = [[5.0, 1.2], [10.0, 1.3]]
    for actual, expected in zip(world_to_local(local_to_world(points, pose), pose), points):
        assert actual == pytest.approx(expected)
    footprint = [[-1.8, -0.9], [-1.8, 0.9], [1.8, -0.9], [1.8, 0.9]]
    assert memory_intrusion([(0, local_to_world(points, pose))], 4_000_000_000, pose, footprint, "left") is None


def test_future_label_excludes_current_crossing_and_threshold_uses_only_design() -> None:
    rows = [
        {"timestamp_ns": t * 1_000_000_000,
         "ground_truth_signed_intrusion_m": value,
         "early_scores": {"one_frame": score}}
        for t, value, score in ((0, -0.2, -0.3), (1, -0.1, 0.0), (2, 0.06, 0.2), (3, 0.08, 0.3))
    ]
    label_future_crossing(rows)
    assert [r["early_eval"] for r in rows] == [True, True, False, False]
    assert [r["early_label"] for r in rows] == [True, True, False, False]
    assert select_threshold(rows, "one_frame")["threshold"] is not None


def test_camera_scan_does_not_call_pitch_change_a_free_win() -> None:
    scan = camera_scan({"width": 1640, "height": 590, "fov_deg": 90,
        "mount_x_m": 1.5, "mount_z_m": 1.6, "mount_pitch_deg": -5})
    assert scan[0]["nearest_ground_x_m"] == pytest.approx(4.975, abs=0.01)
    assert scan[-1]["nearest_ground_x_m"] < scan[0]["nearest_ground_x_m"]
    assert scan[-1]["10m_survives_clrnet_crop"] is False


def test_invalid_ground_truth_excludes_episode_and_is_counted() -> None:
    rows = [
        {"timestamp_ns": 0, "ground_truth_signed_intrusion_m": None,
         "numeric": {"oracle_pose_memory": 0.1}},
        {"timestamp_ns": 100_000_000, "ground_truth_signed_intrusion_m": 0.1,
         "numeric": {"oracle_pose_memory": None}},
    ]
    label_future_crossing(rows)
    assert all(r["early_eval"] is False for r in rows)
    result = numeric_metrics(rows, "oracle_pose_memory")
    assert result["ground_truth_invalid"] == 1
    assert result["coverage_on_valid_ground_truth"] == 0


def test_camera_or_prediction_mismatch_fails_closed(tmp_path) -> None:
    cap = {"camera": {"width": 1640, "mount_pitch_deg": -5}}
    (tmp_path / "capture_report.json").write_text(json.dumps(cap), encoding="utf-8")
    pred_dir = tmp_path / "predictions/clrnet"
    pred_dir.mkdir(parents=True)
    pred = pred_dir / "sample.json"
    pred.write_text("{}\n", encoding="utf-8")
    digest = lambda value: hashlib.sha256(value).hexdigest()
    manifest = {"prediction_count": 1,
        "capture_report_sha256": digest((tmp_path / "capture_report.json").read_bytes()),
        "camera_config_sha256": digest(json.dumps(cap["camera"], sort_keys=True).encode()),
        "prediction_listing_sha256": digest(("sample.json:" + digest(pred.read_bytes()) + "\n").encode()),
        "provider": "CUDAExecutionProvider", "checkpoint_downloaded": False}
    (pred_dir / "inference_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert validate_inference_binding(tmp_path, cap, [pred])["prediction_count"] == 1
    with pytest.raises(RuntimeError, match="provenance mismatch"):
        validate_inference_binding(tmp_path, {"camera": {**cap["camera"], "mount_pitch_deg": -10}}, [pred])
    pred.write_text('{"changed": true}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="provenance mismatch"):
        validate_inference_binding(tmp_path, cap, [pred])
