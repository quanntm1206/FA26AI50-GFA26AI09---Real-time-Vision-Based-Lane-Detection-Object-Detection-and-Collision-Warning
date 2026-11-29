"""R1 must prune RGB proposals without oracle labels or forced straddling."""

import pytest

from scripts.prune_quan_rgb_proposals import select_candidates


def _candidate(anchor, length=100):
    return {"anchor_x_px": anchor, "total_segment_length_px": length,
            "pixel_points": [[anchor, 300], [anchor, 500]],
            "lane_identity": "unknown"}


def test_nearest_two_rejects_far_vegetation_like_proposal() -> None:
    candidates = [_candidate(454), _candidate(1180), _candidate(1512)]
    result = select_candidates(candidates, image_width=1640)
    assert result["selected_indices"] == [0, 1]
    assert result["rejected_indices"] == [2]


def test_same_side_and_missing_are_not_fabricated() -> None:
    candidates = [_candidate(900), _candidate(1100), _candidate(1500)]
    assert select_candidates(candidates, image_width=1640)["selected_indices"] == [0, 1]
    one = select_candidates([_candidate(900)], image_width=1640)
    assert one["selected_indices"] == [0]
    assert one["reason_codes"] == ["ONE_BOUNDARY_ONLY", "IDENTITY_UNKNOWN"]
    none = select_candidates([], image_width=1640)
    assert none["selected_indices"] == []
    assert none["reason_codes"] == ["NO_BOUNDARY", "IDENTITY_UNKNOWN"]


def test_tie_break_is_deterministic_and_invalid_input_aborts() -> None:
    candidates = [_candidate(720, 100), _candidate(920, 200), _candidate(820, 50)]
    assert select_candidates(candidates, image_width=1640)["selected_indices"] == [1, 2]
    with pytest.raises(ValueError, match="invalid anchor"):
        select_candidates([_candidate(float("nan"))], image_width=1640)
