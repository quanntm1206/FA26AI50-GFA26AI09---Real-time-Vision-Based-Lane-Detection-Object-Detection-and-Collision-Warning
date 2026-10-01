import pytest

from adas_baselines.lane.relation import TrackFootprint, classify_track_lane_relation


LEFT = ((0.0, 1.75, 0.0), (20.0, 1.75, 0.0))
RIGHT = ((0.0, -1.75, 0.0), (20.0, -1.75, 0.0))


def track(
    lateral_m: float,
    *,
    longitudinal_m: float = 10.0,
    lateral_velocity_mps: float = 0.0,
    timestamp_ns: int = 1_000_000_000,
) -> TrackFootprint:
    return TrackFootprint(
        track_id="track-1",
        longitudinal_m=longitudinal_m,
        lateral_m=lateral_m,
        half_width_m=0.8,
        lateral_velocity_mps=lateral_velocity_mps,
        uncertainty_m=0.10,
        timestamp_ns=timestamp_ns,
    )


@pytest.mark.parametrize(
    ("observation", "expected"),
    [
        (track(0.0), "SAME_LANE"),
        (track(4.0), "ADJACENT"),
        (track(4.0, lateral_velocity_mps=-1.5), "CUT_IN"),
        (track(9.0), "OUTSIDE_COVERAGE"),
        (track(0.0, longitudinal_m=30.0), "OUTSIDE_COVERAGE"),
    ],
)
def test_track_lane_relations(observation: TrackFootprint, expected: str) -> None:
    relation = classify_track_lane_relation(
        track=observation,
        left_boundary_ground_points_m=LEFT,
        right_boundary_ground_points_m=RIGHT,
        lane_timestamp_ns=1_000_000_000,
        range_timestamp_ns=1_000_000_000,
        now_ns=1_100_000_000,
        calibration_valid=True,
    )

    assert relation.relation == expected


def test_relation_fails_closed_for_stale_or_one_boundary_input() -> None:
    stale = classify_track_lane_relation(
        track=track(0.0, timestamp_ns=0),
        left_boundary_ground_points_m=LEFT,
        right_boundary_ground_points_m=RIGHT,
        lane_timestamp_ns=1_000_000_000,
        range_timestamp_ns=1_000_000_000,
        now_ns=1_100_000_000,
        calibration_valid=True,
    )
    one_boundary = classify_track_lane_relation(
        track=track(0.0),
        left_boundary_ground_points_m=LEFT,
        right_boundary_ground_points_m=(),
        lane_timestamp_ns=1_000_000_000,
        range_timestamp_ns=1_000_000_000,
        now_ns=1_100_000_000,
        calibration_valid=True,
    )

    assert stale.relation == "UNKNOWN"
    assert "TRACK_STALE" in stale.reason_codes
    assert one_boundary.relation == "UNKNOWN"
    assert "LANE_BOUNDARY_INCOMPLETE" in one_boundary.reason_codes


def test_right_side_cut_in_and_stable_adjacent_track() -> None:
    def classify(observation: TrackFootprint):
        return classify_track_lane_relation(
            track=observation,
            left_boundary_ground_points_m=LEFT,
            right_boundary_ground_points_m=RIGHT,
            lane_timestamp_ns=1_000_000_000,
            range_timestamp_ns=1_000_000_000,
            now_ns=1_000_000_000,
            calibration_valid=True,
        )

    assert classify(track(-4.0, lateral_velocity_mps=1.5)).relation == "CUT_IN"
    assert classify(track(-4.0, lateral_velocity_mps=0.0)).relation == "ADJACENT"


@pytest.mark.parametrize(
    ("track_timestamp", "lane_timestamp", "range_timestamp", "reason"),
    [
        (1_000_000_000, 1_000_000_000, 699_999_999, "RANGE_STALE"),
        (1_000_000_000, 699_999_999, 1_000_000_000, "LANE_STALE"),
        (699_999_999, 1_000_000_000, 1_000_000_000, "TRACK_STALE"),
    ],
)
def test_each_stale_input_fails_closed(
    track_timestamp: int, lane_timestamp: int, range_timestamp: int, reason: str
) -> None:
    relation = classify_track_lane_relation(
        track=track(0.0, timestamp_ns=track_timestamp),
        left_boundary_ground_points_m=LEFT,
        right_boundary_ground_points_m=RIGHT,
        lane_timestamp_ns=lane_timestamp,
        range_timestamp_ns=range_timestamp,
        now_ns=1_000_000_000,
        calibration_valid=True,
    )
    assert relation.relation == "UNKNOWN"
    assert reason in relation.reason_codes


def test_ground_footprint_not_perspective_bbox_controls_relation() -> None:
    # A 2-D image bbox could cover the image-center vanishing point; the
    # contract deliberately classifies only the calibrated ground footprint.
    relation = classify_track_lane_relation(
        track=track(9.0),
        left_boundary_ground_points_m=LEFT,
        right_boundary_ground_points_m=RIGHT,
        lane_timestamp_ns=1_000_000_000,
        range_timestamp_ns=1_000_000_000,
        now_ns=1_000_000_000,
        calibration_valid=True,
    )
    assert relation.relation == "OUTSIDE_COVERAGE"


def test_invalid_calibration_and_no_boundary_are_unknown() -> None:
    arguments = dict(
        track=track(0.0), lane_timestamp_ns=1_000_000_000,
        range_timestamp_ns=1_000_000_000, now_ns=1_000_000_000,
    )
    invalid = classify_track_lane_relation(
        **arguments, left_boundary_ground_points_m=LEFT,
        right_boundary_ground_points_m=RIGHT, calibration_valid=False,
    )
    no_boundary = classify_track_lane_relation(
        **arguments, left_boundary_ground_points_m=(),
        right_boundary_ground_points_m=(), calibration_valid=True,
    )
    assert invalid.relation == "UNKNOWN"
    assert "CALIBRATION_UNAVAILABLE" in invalid.reason_codes
    assert no_boundary.relation == "UNKNOWN"
    assert "LANE_BOUNDARY_INCOMPLETE" in no_boundary.reason_codes
