from dataclasses import replace

import pytest

from adas_baselines.lane.relation import TrackFootprint, classify_track_lane_relation
from adas_baselines.lane.risk_gate import select_lane_risk_candidates


LEFT = ((0.0, 1.75, 0.0), (20.0, 1.75, 0.0))
RIGHT = ((0.0, -1.75, 0.0), (20.0, -1.75, 0.0))
NOW = 1_000_000_000


def relation(track_id: str, lateral: float, velocity: float = 0.0):
    track = TrackFootprint(track_id, 10.0, lateral, 0.8, velocity, 0.1, NOW)
    return classify_track_lane_relation(
        track=track, left_boundary_ground_points_m=LEFT, right_boundary_ground_points_m=RIGHT,
        lane_timestamp_ns=NOW, range_timestamp_ns=NOW, now_ns=NOW, calibration_valid=True,
    )


def test_only_same_lane_and_actual_cut_in_are_risk_candidates() -> None:
    decision = select_lane_risk_candidates(
        relations=(relation("same", 0), relation("adjacent", 4), relation("left-cut", 4, -1.5),
                   relation("right-cut", -4, 1.5), relation("far", 9)),
        lane_state="CENTERED", timestamp_ns=NOW,
    )
    assert decision.primary_track_ids == ("same",)
    assert decision.conditional_cut_in_ids == ("left-cut", "right-cut")
    assert decision.excluded_track_ids == ("adjacent", "far")
    assert decision.abstained_track_ids == ()
    assert decision.to_dict()["risk_score"] is None


def test_unknown_lane_or_stale_relation_never_enables_risk() -> None:
    same = relation("same", 0)
    unknown = select_lane_risk_candidates(relations=(same,), lane_state="UNKNOWN", timestamp_ns=NOW)
    stale = select_lane_risk_candidates(relations=(replace(same, freshness_ms=300.001),),
                                        lane_state="CENTERED", timestamp_ns=NOW)
    mismatched = select_lane_risk_candidates(relations=(replace(same, timestamp_ns=NOW - 1),),
                                             lane_state="CENTERED", timestamp_ns=NOW)
    assert unknown.abstained_track_ids == stale.abstained_track_ids == mismatched.abstained_track_ids == ("same",)
    assert not unknown.primary_track_ids and not stale.primary_track_ids and not mismatched.primary_track_ids


def test_duplicate_track_id_is_rejected() -> None:
    same = relation("duplicate", 0)
    with pytest.raises(ValueError, match="duplicate"):
        select_lane_risk_candidates(relations=(same, same), lane_state="CENTERED", timestamp_ns=NOW)
