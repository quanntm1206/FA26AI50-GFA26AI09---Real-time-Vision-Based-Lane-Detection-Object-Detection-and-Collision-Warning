import numpy as np

from scripts.quan_x_ego_selector import (
    CausalNearestCenter,
    coordinates_in_original_image,
    select_nearest_center,
)


def test_rejects_out_of_image_without_clipping():
    assert coordinates_in_original_image(np.array([[10.0, 10.0], [200.0, 100.0]]), 1640, 590)
    assert not coordinates_in_original_image(np.array([[10.0, 10.0], [1641.0, 100.0]]), 1640, 590)
    assert not coordinates_in_original_image(np.array([[10.0, 10.0], [np.nan, 100.0]]), 1640, 590)


def test_nearest_center_requires_two_straddling_anchor_points():
    lanes = [
        {"pixel_points": [[400.0, 580.0], [700.0, 280.0]]},
        {"pixel_points": [[1200.0, 580.0], [900.0, 280.0]]},
        {"pixel_points": [[1500.0, 400.0], [1100.0, 280.0]]},
    ]
    result = select_nearest_center(lanes, width=1640, height=590, anchor_y_fraction=.92)
    assert result["selected_indices"] == [0, 1]
    assert result["reason_codes"] == []


def test_nearest_center_abstains_when_side_missing_or_ambiguous():
    left = {"pixel_points": [[400.0, 580.0], [700.0, 280.0]]}
    assert select_nearest_center([left], width=1640, height=590,
                                 anchor_y_fraction=.92)["selected_indices"] == []
    duplicate = {"pixel_points": [[410.0, 580.0], [710.0, 280.0]]}
    result = select_nearest_center([left, duplicate], width=1640, height=590,
                                   anchor_y_fraction=.92)
    assert result["selected_indices"] == []
    assert "MISSING_RIGHT" in result["reason_codes"]


def test_causal_gate_rejects_jump_and_never_fills_missing_side():
    tracker = CausalNearestCenter()
    first = [
        {"pixel_points": [[400.0, 580.0], [700.0, 280.0]]},
        {"pixel_points": [[1200.0, 580.0], [900.0, 280.0]]},
    ]
    assert tracker.select(first, timestamp_ns=1_000_000_000, width=1640,
                          height=590)["selected_indices"] == [0, 1]
    assert tracker.select(first[:1], timestamp_ns=1_100_000_000, width=1640,
                          height=590)["selected_indices"] == []
    moved = [first[0], {"pixel_points": [[1400.0, 580.0], [1100.0, 280.0]]}]
    jump = tracker.select(moved, timestamp_ns=1_200_000_000, width=1640,
                          height=590)
    assert jump["selected_indices"] == []
    assert "RIGHT_JUMP" in jump["reason_codes"]
    # Expired memory cannot be used as a synthetic replacement; a fresh
    # complete observation may establish new state after the 0.3s TTL.
    assert tracker.select(moved, timestamp_ns=1_700_000_000, width=1640,
                          height=590)["selected_indices"] == [0, 1]


def test_causal_gate_rejects_nonmonotonic_time():
    tracker = CausalNearestCenter()
    lanes = [
        {"pixel_points": [[400.0, 580.0], [700.0, 280.0]]},
        {"pixel_points": [[1200.0, 580.0], [900.0, 280.0]]},
    ]
    tracker.select(lanes, timestamp_ns=1_000, width=1640, height=590)
    result = tracker.select(lanes, timestamp_ns=999, width=1640, height=590)
    assert result["selected_indices"] == []
    assert "NON_MONOTONIC_TIMESTAMP" in result["reason_codes"]
