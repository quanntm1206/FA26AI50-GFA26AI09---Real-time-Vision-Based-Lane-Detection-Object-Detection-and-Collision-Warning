import json
import os
import hashlib
from pathlib import Path

import pytest

from scripts import run_quan_step_c_replay


def test_step_c_replay_checks_expected_state_and_relation(tmp_path: Path) -> None:
    fixture = {
        "schema": "quan-step-c-replay-fixture-v1",
        "evidence_domain": "synthetic_contract_fixture",
        "vehicle_profile": {
            "vehicle_profile_id": "car",
            "vehicle_width_m": 1.8,
            "vehicle_length_m": 4.4,
            "camera_lateral_offset_m": 0.0,
            "front_axle_offset_m": 1.2,
            "ego_footprint_polygon_m": [[2.2, 0.9], [2.2, -0.9], [-2.2, -0.9], [-2.2, 0.9]],
        },
        "frames": [
            {
                "frame_id": "0001",
                "timestamp_ns": 1_000_000_000,
                "calibration_valid": True,
                "road_plane_confidence": 0.9,
                "uncertainty_m": 0.04,
                "lateral_velocity_mps": 0.0,
                "left_boundary_ground_points_m": [[0.0, 1.75, 0.0], [20.0, 1.75, 0.0]],
                "right_boundary_ground_points_m": [[0.0, -1.75, 0.0], [20.0, -1.75, 0.0]],
                "expected_state": "CENTERED",
                "tracks": [
                    {
                        "track_id": "t1",
                        "longitudinal_m": 10.0,
                        "lateral_m": 0.0,
                        "half_width_m": 0.8,
                        "lateral_velocity_mps": 0.0,
                        "uncertainty_m": 0.1,
                        "timestamp_ns": 1_000_000_000,
                        "range_timestamp_ns": 1_000_000_000,
                        "expected_relation": "SAME_LANE",
                    }
                ],
            }
        ],
    }
    source = tmp_path / "fixture.json"
    source.write_text(json.dumps(fixture), encoding="utf-8")

    report, records = run_quan_step_c_replay.run_replay(source)

    assert report["status"] == "software_replay_pass"
    assert report["live_path_status"] == "pending"
    assert records[0]["lane_position"]["state"] == "CENTERED"
    assert records[0]["track_lane_relations"][0]["relation"] == "SAME_LANE"
    assert records[0]["contract_version"] == "2.0"
    assert report["state_counts"] == {"CENTERED": 1}
    assert report["metric_valid_frame_count"] == 1


def test_recorded_replay_requires_hashed_source_and_projection_provenance(tmp_path: Path) -> None:
    fixture = {
        "schema": "quan-step-c-replay-fixture-v1",
        "evidence_domain": "recorded_replay",
        "vehicle_profile": {
            "vehicle_profile_id": "car",
            "vehicle_width_m": 1.8,
            "vehicle_length_m": 4.4,
            "camera_lateral_offset_m": 0.0,
            "front_axle_offset_m": 1.2,
            "ego_footprint_polygon_m": [[2.2, 0.9], [2.2, -0.9], [-2.2, -0.9], [-2.2, 0.9]],
        },
        "frames": [],
    }
    source = tmp_path / "fixture.json"
    source.write_text(json.dumps(fixture), encoding="utf-8")

    with pytest.raises(ValueError, match="recorded replay provenance"):
        run_quan_step_c_replay.run_replay(source)


def test_recorded_replay_reports_validated_provenance(tmp_path: Path) -> None:
    fixture = {
        "schema": "quan-step-c-replay-fixture-v1",
        "evidence_domain": "recorded_replay",
        "provenance": {
            "source_frames": [{"path": "frame.jpg", "sha256": "a" * 64}],
            "lane_predictions": [{"path": "lanes.json", "sha256": "b" * 64}],
            "projection_profile": {
                "kind": "software_fixture",
                "path": "camera.json",
                "sha256": "c" * 64,
            },
            "claim_scope": "recorded_lane_predictions_with_software_projection_no_metric_accuracy_claim",
        },
        "vehicle_profile": {
            "vehicle_profile_id": "car",
            "vehicle_width_m": 1.8,
            "vehicle_length_m": 4.4,
            "camera_lateral_offset_m": 0.0,
            "front_axle_offset_m": 1.2,
            "ego_footprint_polygon_m": [[2.2, 0.9], [2.2, -0.9], [-2.2, -0.9], [-2.2, 0.9]],
        },
        "frames": [],
    }
    source = tmp_path / "fixture.json"
    source.write_text(json.dumps(fixture), encoding="utf-8")

    report, _ = run_quan_step_c_replay.run_replay(source)

    assert report["status"] == "recorded_replay_pass"
    assert report["provenance_validated"] is True
    assert report["projection_profile_kind"] == "software_fixture"


def _synthetic_fixture_with_frame(frame: dict) -> dict:
    return {
        "schema": "quan-step-c-replay-fixture-v1",
        "evidence_domain": "synthetic_contract_fixture",
        "vehicle_profile": {
            "vehicle_profile_id": "car",
            "vehicle_width_m": 1.8,
            "vehicle_length_m": 4.4,
            "camera_lateral_offset_m": 0.0,
            "front_axle_offset_m": 1.2,
            "ego_footprint_polygon_m": [[2.2, 0.9], [2.2, -0.9], [-2.2, -0.9], [-2.2, 0.9]],
        },
        "frames": [frame],
    }


def _frame(**changes: object) -> dict:
    frame = {
        "frame_id": "0001",
        "timestamp_ns": 1_000_000_000,
        "calibration_valid": True,
        "road_plane_confidence": 0.9,
        "uncertainty_m": 0.04,
        "lateral_velocity_mps": 0.0,
        "left_boundary_ground_points_m": [[0.0, 1.75, 0.0], [20.0, 1.75, 0.0]],
        "right_boundary_ground_points_m": [[0.0, -1.75, 0.0], [20.0, -1.75, 0.0]],
        "tracks": [],
    }
    frame.update(changes)
    return frame


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"left_boundary_ground_points_m": [], "right_boundary_ground_points_m": []}, "LANE_BOUNDARIES_UNAVAILABLE"),
        ({"calibration_valid": False}, "CALIBRATION_UNAVAILABLE"),
        ({"road_plane_confidence": 0.1}, "ROAD_PLANE_LOW_CONFIDENCE"),
    ],
)
def test_replay_fails_closed_without_geometry_or_valid_calibration(
    tmp_path: Path, changes: dict, reason: str
) -> None:
    frame = _frame(**changes, legal_severity="solid", speed_mps=20.0, speed_reliable=True)
    source = tmp_path / "fixture.json"
    source.write_text(json.dumps(_synthetic_fixture_with_frame(frame)), encoding="utf-8")

    report, records = run_quan_step_c_replay.run_replay(source)

    assert report["status"] == "software_replay_pass"
    assert report["metric_valid_frame_count"] == 0
    position = records[0]["lane_position"]
    alert = records[0]["lane_alert"]
    assert position["state"] == "UNKNOWN"
    assert reason in position["reason_codes"]
    assert reason in alert["reason_codes"]
    for field in (
        "lane_width_m", "center_offset_m", "left_clearance_m", "right_clearance_m",
        "left_intrusion_m", "right_intrusion_m", "correction_to_center_m",
        "heading_error_deg", "time_to_lane_crossing_s",
    ):
        assert position[field] is None
    assert alert["position_severity"] == "unknown"
    assert alert["intrusion_cm"] is None
    assert alert["correction_cm_rounded"] is None
    assert alert["audio_allowed"] is False
    assert alert["haptic_allowed"] is False


def test_replay_one_boundary_keeps_only_observable_side(tmp_path: Path) -> None:
    frame = _frame(right_boundary_ground_points_m=[])
    source = tmp_path / "fixture.json"
    source.write_text(json.dumps(_synthetic_fixture_with_frame(frame)), encoding="utf-8")

    report, records = run_quan_step_c_replay.run_replay(source)

    assert report["status"] == "software_replay_pass"
    position = records[0]["lane_position"]
    alert = records[0]["lane_alert"]
    assert position["left_clearance_m"] is not None
    assert position["right_clearance_m"] is None
    assert position["right_intrusion_m"] is None
    assert position["lane_width_m"] is None
    assert position["center_offset_m"] is None
    assert position["correction_to_center_m"] is None
    assert position["time_to_lane_crossing_s"] is None
    assert "RIGHT_BOUNDARY_UNAVAILABLE" in position["reason_codes"]
    assert alert["correction_cm_rounded"] is None


def test_replay_rejects_non_boolean_calibration_flag(tmp_path: Path) -> None:
    source = tmp_path / "fixture.json"
    source.write_text(
        json.dumps(_synthetic_fixture_with_frame(_frame(calibration_valid="false"))),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="calibration_valid must be a boolean"):
        run_quan_step_c_replay.run_replay(source)


def test_frozen_recorded_replay_provenance_and_scope_when_supplied() -> None:
    root = os.environ.get("ADAS_QUAN_ARTIFACT_ROOT")
    if not root:
        pytest.skip("set ADAS_QUAN_ARTIFACT_ROOT for external frozen replay verification")
    run_root = Path(root) / "lane" / "step_c" / "20260928" / "recorded_replay_clrnet_val"
    fixture_path = run_root / "fixture.json"
    report_path = run_root / "replay_report.json"
    records_path = run_root / "replay_records.jsonl"
    if not fixture_path.is_file() or not report_path.is_file() or not records_path.is_file():
        pytest.fail(f"frozen recorded replay missing under {run_root}")
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    frozen_report = json.loads(report_path.read_text(encoding="utf-8"))
    frozen_records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()]
    replay_report, replay_records = run_quan_step_c_replay.run_replay(fixture_path)

    assert len(fixture["frames"]) == len(frozen_records) == len(replay_records) == 30
    assert frozen_report["source_fixture_sha256"] == hashlib.sha256(fixture_path.read_bytes()).hexdigest()
    assert replay_report["status"] == frozen_report["status"] == "recorded_replay_pass"
    assert replay_report["mismatches"] == frozen_report["mismatches"] == []
    assert replay_report["metric_valid_frame_count"] == frozen_report["metric_valid_frame_count"] == 30
    assert replay_report["projection_profile_kind"] == "software_fixture"
    assert "no_metric_accuracy_claim" in replay_report["claim_scope"]
    assert {frame["timestamp_source"] for frame in fixture["frames"]} == {
        "synthetic_monotonic_10hz_for_replay_only"
    }
    assert [frame["frame_id"] for frame in fixture["frames"]] == [record["frame_id"] for record in replay_records]
    assert json.loads(json.dumps(replay_records)) == frozen_records
    for frame, record in zip(fixture["frames"], replay_records, strict=True):
        assert record["contract_version"] == "2.0"
        assert record["timestamp_ns"] == frame["timestamp_ns"]
        assert frame["source_image"] in fixture["provenance"]["source_frames"]
        assert frame["lane_prediction"] in fixture["provenance"]["lane_predictions"]
    for field in ("source_frames", "lane_predictions"):
        assert len(fixture["provenance"][field]) == 30
        for item in fixture["provenance"][field]:
            path = Path(item["path"])
            assert path.is_file(), path
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
    for field in ("projection_profile", "validation_report"):
        item = fixture["provenance"][field]
        assert hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() == item["sha256"]
    projection = json.loads(Path(fixture["provenance"]["projection_profile"]["path"]).read_text(encoding="utf-8"))
    assert (projection["image_width"], projection["image_height"]) == (1640, 590)
    pixels = []
    for item in fixture["provenance"]["lane_predictions"]:
        for line in Path(item["path"]).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            values = [float(value) for value in line.split()]
            assert len(values) % 2 == 0
            pixels.extend(zip(values[::2], values[1::2], strict=True))
    assert pixels
    assert all(0 <= x < projection["image_width"] and 0 <= y < projection["image_height"] for x, y in pixels)
    assert any(x > 800 and y > 320 for x, y in pixels)  # original image, not the 800x320 model tensor
