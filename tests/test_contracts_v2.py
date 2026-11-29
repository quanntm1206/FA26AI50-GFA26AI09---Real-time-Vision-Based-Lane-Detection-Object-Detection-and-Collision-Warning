import json
from pathlib import Path

import pytest

from adas_baselines.contracts import BBox, Detection, FrameRecord, Timing, ValidationError
from adas_baselines.contracts_v2 import (
    CONTRACT_VERSION_V2,
    FrameRecordV2,
    GeometricRangeEstimate,
    LaneAlert,
    LanePositionEstimate,
    RangeAuxEstimate,
    TrackLaneRelation,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def range_aux() -> RangeAuxEstimate:
    return RangeAuxEstimate(
        track_id="track-7",
        broad_class="car",
        size_family="sedan_hatchback",
        size_family_confidence=0.82,
        dimensions_m=(4.5, 1.8, 1.5),
        dimensions_sigma_m=(0.3, 0.15, 0.12),
        yaw_deg=12.0,
        yaw_sigma_deg=3.0,
        contact_point_px=(640.0, 700.0),
        contact_point_sigma_px=2.5,
        timestamp_ns=1_000_000_000,
    )


def geometric_range() -> GeometricRangeEstimate:
    return GeometricRangeEstimate(
        track_id="track-7",
        range_longitudinal_m=18.2,
        range_lateral_m=-0.4,
        range_sigma_m=0.9,
        size_range_m=18.8,
        ground_plane_range_m=17.9,
        temporal_range_m=18.1,
        valid_cues=("size", "ground_plane", "temporal"),
        confidence=0.86,
        stale=False,
        reason_codes=(),
        timestamp_ns=1_000_000_000,
    )


def lane_position(*, uncertainty_m: float = 0.04) -> LanePositionEstimate:
    return LanePositionEstimate(
        lane_width_m=3.5,
        center_offset_m=0.28,
        left_clearance_m=0.57,
        right_clearance_m=1.13,
        left_intrusion_m=0.0,
        right_intrusion_m=0.0,
        correction_to_center_m=-0.28,
        heading_error_deg=1.2,
        lateral_velocity_mps=0.08,
        time_to_lane_crossing_s=7.1,
        uncertainty_m=uncertainty_m,
        state="CENTERED",
        reason_codes=(),
        timestamp_ns=1_000_000_000,
    )


def lane_alert() -> LaneAlert:
    return LaneAlert(
        side="left",
        position_severity="approaching",
        legal_severity="none",
        intrusion_cm=0.0,
        correction_direction="right",
        correction_cm_rounded=30,
        audio_allowed=False,
        haptic_allowed=False,
        reason_codes=(),
    )


def track_lane_relation() -> TrackLaneRelation:
    return TrackLaneRelation(
        track_id="track-7",
        relation="SAME_LANE",
        lane_interval_m=(-1.75, 1.75),
        current_lateral_interval_m=(-1.2, 0.4),
        predicted_lateral_interval_m=(-1.0, 0.6),
        prediction_horizon_s=2.0,
        freshness_ms=40.0,
        uncertainty_m=0.10,
        reason_codes=("FOOTPRINT_OVERLAPS_EGO_LANE",),
        timestamp_ns=1_000_000_000,
    )


@pytest.mark.parametrize(
    "value",
    [range_aux(), geometric_range(), lane_position(), lane_alert()],
)
def test_v2_contracts_have_strict_json_round_trip(value: object) -> None:
    payload = json.loads(json.dumps(value.to_dict()))
    assert type(value).from_dict(payload) == value

    payload["unexpected"] = True
    with pytest.raises(ValidationError, match="unknown fields"):
        type(value).from_dict(payload)


def test_v2_contracts_use_null_and_reject_non_finite_values() -> None:
    unavailable = GeometricRangeEstimate(
        track_id="track-8",
        range_longitudinal_m=None,
        range_lateral_m=None,
        range_sigma_m=None,
        size_range_m=None,
        ground_plane_range_m=None,
        temporal_range_m=None,
        valid_cues=(),
        confidence=0.0,
        stale=True,
        reason_codes=("NO_VALID_RANGE_CUE",),
        timestamp_ns=2_000_000_000,
    )
    assert unavailable.to_dict()["range_longitudinal_m"] is None

    with pytest.raises(ValidationError, match="finite"):
        GeometricRangeEstimate(
            **{**unavailable.to_dict(), "range_longitudinal_m": float("nan")}
        )
    with pytest.raises(ValidationError, match="finite"):
        LanePositionEstimate(
            **{**lane_position().to_dict(), "uncertainty_m": float("inf")}
        )


def test_frame_record_v2_round_trip_and_v1_adapter_preserve_legacy_outputs() -> None:
    legacy = FrameRecord(
        frame_id="000007",
        timestamp_seconds=1.25,
        detections=(Detection("car", 0.91, BBox(10, 20, 110, 220), track_id="track-7"),),
        timing=Timing(1.0, 5.0, 2.0),
    )

    record = FrameRecordV2.from_v1(
        legacy,
        range_aux_estimates=(range_aux(),),
        geometric_ranges=(geometric_range(),),
        lane_position=lane_position(),
        lane_alert=lane_alert(),
        track_lane_relations=(track_lane_relation(),),
    )

    assert record.contract_version == CONTRACT_VERSION_V2
    assert record.timestamp_ns == 1_250_000_000
    assert record.detections == legacy.detections
    assert record.track_lane_relations[0].relation == "SAME_LANE"
    assert FrameRecordV2.from_dict(json.loads(json.dumps(record.to_dict()))) == record


def test_frame_record_v2_rejects_wrong_contract_version() -> None:
    record = FrameRecordV2.from_v1(FrameRecord("1", 0.0))
    payload = record.to_dict()
    payload["contract_version"] = "1.0"
    with pytest.raises(ValidationError, match="unsupported contract_version"):
        FrameRecordV2.from_dict(payload)


def test_android_golden_frame_is_accepted_by_python_contract() -> None:
    fixture = json.loads(
        (
            PROJECT_ROOT
            / "archive/android_early_shell/app/src/test/resources/frame_record_v2.json"
        ).read_text(encoding="utf-8")
    )

    record = FrameRecordV2.from_dict(fixture)

    assert record.contract_version == CONTRACT_VERSION_V2
    assert record.geometric_ranges[0].track_id == "track-7"
    assert record.lane_position is not None
    assert record.lane_position.correction_to_center_m == -0.28
    assert record.track_lane_relations[0].track_id == "track-7"


def test_track_lane_relation_rejects_unknown_enum_and_reversed_intervals() -> None:
    with pytest.raises(ValidationError, match="relation"):
        TrackLaneRelation(**{**track_lane_relation().to_dict(), "relation": "MAYBE"})
    with pytest.raises(ValidationError, match="lane_interval_m"):
        TrackLaneRelation(**{**track_lane_relation().to_dict(), "lane_interval_m": (1.0, -1.0)})
