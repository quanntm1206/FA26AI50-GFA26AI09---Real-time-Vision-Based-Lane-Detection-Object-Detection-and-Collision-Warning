"""Golden Lane-to-Object/Range fixtures; no fabricated collision warning."""

import hashlib
import json
from pathlib import Path

import pytest

from adas_baselines.contracts_v2 import LanePositionEstimate, TrackLaneRelation
from adas_baselines.lane.intrusion import VehicleProfile
from adas_baselines.lane.position import build_lane_alert, estimate_lane_position
from adas_baselines.lane.relation import TrackFootprint, classify_track_lane_relation
from adas_baselines.lane.risk_gate import select_lane_risk_candidates


ROOT = Path(__file__).resolve().parents[2] / ".artifacts/handoffs/lane-object-range-integration-fixtures"
INDEX = json.loads((ROOT / "index.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("entry", INDEX["fixtures"], ids=lambda entry: entry["fixture_id"])
def test_golden_relation_position_and_risk_gate(entry: dict) -> None:
    path = Path(entry["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    fixture = json.loads(path.read_text(encoding="utf-8"))
    assert fixture["contract_version"] == "2.0"
    inputs = fixture["input"]
    timestamp = fixture["timestamp_ns"]
    assert timestamp == inputs["now_ns"]
    position = estimate_lane_position(
        left_boundary_ground_points_m=inputs["left_boundary_ground_points_m"],
        right_boundary_ground_points_m=inputs["right_boundary_ground_points_m"],
        vehicle_profile=VehicleProfile(**inputs["vehicle_profile"]),
        calibration_valid=inputs["calibration_valid"],
        road_plane_confidence=inputs["road_plane_confidence"],
        uncertainty_m=inputs["lane_uncertainty_m"], lateral_velocity_mps=0,
        timestamp_ns=timestamp,
    )
    relation = classify_track_lane_relation(
        track=TrackFootprint(**inputs["track_footprint"]),
        left_boundary_ground_points_m=inputs["left_boundary_ground_points_m"],
        right_boundary_ground_points_m=inputs["right_boundary_ground_points_m"],
        lane_timestamp_ns=inputs["lane_timestamp_ns"],
        range_timestamp_ns=inputs["range_timestamp_ns"],
        now_ns=timestamp, calibration_valid=inputs["calibration_valid"],
    )
    gate = select_lane_risk_candidates(relations=[relation], lane_state=position.state,
                                       timestamp_ns=timestamp)
    alert = build_lane_alert(position, speed_mps=20, speed_reliable=True)
    expected = fixture["expected"]
    normalized = lambda value: json.loads(json.dumps(value, allow_nan=False))
    assert normalized(position.to_dict()) == expected["lane_position_estimate"]
    assert normalized(relation.to_dict()) == expected["track_lane_relation"]
    assert normalized(gate.to_dict()) == expected["risk_candidate_gate"]
    assert normalized(alert.to_dict()) == expected["lane_alert"]
    LanePositionEstimate.from_dict(expected["lane_position_estimate"])
    TrackLaneRelation.from_dict(expected["track_lane_relation"])
    assert relation.relation == expected["relation_enum"]
    assert gate.to_dict()["warning_allowed"] is False
    assert gate.to_dict()["risk_score"] is None
    assert expected["forward_collision_warning_allowed"] is False
    track_id = inputs["track_footprint"]["track_id"]
    bucket = expected["gate_bucket"]
    key = {"primary": "primary_track_ids", "conditional": "conditional_cut_in_ids",
           "excluded": "excluded_track_ids", "abstained": "abstained_track_ids"}[bucket]
    assert track_id in gate.to_dict()[key]
    if fixture["fixture_id"] == "one_boundary":
        assert position.lane_width_m is None
        assert position.correction_to_center_m is None
    if fixture["fixture_id"] == "uncertain_numeric":
        assert position.correction_to_center_m is not None
        assert alert.correction_cm_rounded is None
        assert "NUMERIC_OUTPUT_SUPPRESSED" in alert.reason_codes


def test_fixture_timestamps_monotonic() -> None:
    values = [json.loads(Path(entry["path"]).read_text(encoding="utf-8"))["timestamp_ns"]
              for entry in INDEX["fixtures"]]
    assert values == sorted(values)
    assert len(values) == len(set(values))
