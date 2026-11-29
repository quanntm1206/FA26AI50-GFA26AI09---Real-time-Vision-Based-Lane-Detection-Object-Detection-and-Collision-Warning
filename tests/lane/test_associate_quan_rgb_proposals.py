"""Causal association may use RGB anchors and timestamps, never oracle labels."""

import pytest

from scripts.associate_quan_rgb_proposals import CausalRgbSelector


def _candidate(anchor):
    return {"anchor_x_px": anchor, "total_segment_length_px": 100,
            "lane_identity": "unknown"}


def test_seed_and_same_side_identity_without_forcing_straddle():
    selector = CausalRgbSelector()
    first = selector.select([_candidate(900), _candidate(1000), _candidate(1500)],
                            timestamp_ns=1_000_000_000, image_width=1640)
    assert first["selected_indices"] == [0, 1]
    assert first["track_to_candidate"] == {"track_0": 0, "track_1": 1}
    second = selector.select([_candidate(910), _candidate(1010), _candidate(1500)],
                             timestamp_ns=1_100_000_000, image_width=1640)
    assert second["selected_indices"] == [0, 1]
    assert second["lane_identity"] == "unknown"
    assert second["numeric_ready"] is False


def test_global_matching_prefers_two_distinct_matches_to_one_nearest():
    selector = CausalRgbSelector(max_anchor_velocity_px_per_s=1600)
    selector.select([_candidate(700), _candidate(900)],
                    timestamp_ns=1_000_000_000, image_width=1640)
    # At 100 ms, track_0 can reach only candidate 0; track_1 can reach both.
    result = selector.select([_candidate(800), _candidate(1050)],
                             timestamp_ns=1_100_000_000, image_width=1640)
    assert result["track_to_candidate"] == {"track_0": 0, "track_1": 1}
    assert len(set(result["track_to_candidate"].values())) == 2


def test_missing_current_observation_is_not_emitted_and_stale_track_expires():
    selector = CausalRgbSelector()
    selector.select([_candidate(700), _candidate(900)],
                    timestamp_ns=1_000_000_000, image_width=1640)
    missing = selector.select([], timestamp_ns=1_100_000_000, image_width=1640)
    assert missing["selected_indices"] == []
    assert missing["reason_codes"] == ["NO_BOUNDARY", "IDENTITY_UNKNOWN"]
    stale = selector.select([_candidate(705), _candidate(905)],
                            timestamp_ns=1_300_000_001, image_width=1640)
    assert stale["selected_indices"] == []
    assert stale["track_to_candidate"] == {}


def test_one_boundary_then_reacquire_within_age_and_nonmonotonic_rejected():
    selector = CausalRgbSelector()
    selector.select([_candidate(700), _candidate(900)],
                    timestamp_ns=1_000_000_000, image_width=1640)
    one = selector.select([_candidate(710)],
                          timestamp_ns=1_100_000_000, image_width=1640)
    assert one["selected_indices"] == [0]
    assert one["reason_codes"] == ["ONE_BOUNDARY_ONLY", "IDENTITY_UNKNOWN"]
    with pytest.raises(ValueError, match="timestamp"):
        selector.select([_candidate(715)], timestamp_ns=1_100_000_000,
                        image_width=1640)
    both = selector.select([_candidate(720), _candidate(910)],
                           timestamp_ns=1_200_000_000, image_width=1640)
    assert both["selected_indices"] == [0, 1]

