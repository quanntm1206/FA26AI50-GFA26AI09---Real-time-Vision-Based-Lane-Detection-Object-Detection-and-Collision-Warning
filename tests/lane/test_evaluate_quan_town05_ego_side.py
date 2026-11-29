"""Town05 side evaluator is fail-closed and compares frozen index subsets."""

import numpy as np
import pytest

from scripts.evaluate_quan_town05_ego_side import assess_methods


def test_frozen_index_subsets_get_same_side_reference():
    left = np.zeros((100, 100), dtype=bool)
    right = np.zeros_like(left)
    left[20:81, 20] = True
    right[20:81, 80] = True
    candidates = [{"pixel_points": [[20, y] for y in range(20, 81, 10)]},
                  {"pixel_points": [[80, y] for y in range(20, 81, 10)]}]
    indices = {"no_pruning": [0, 1], "r1b": [0, 1], "s0b": [0]}
    result = assess_methods(candidates, indices, left, right,
                            thresholds={"row_distance_px_max": 5,
                                        "min_visible_overlap_rows": 5,
                                        "min_paint_row_recall": .5,
                                        "min_conditional_alignment": .8})
    assert result["no_pruning"]["matched_sides"] == ["left", "right"]
    assert result["s0b"]["matched_sides"] == ["left"]
    assert result["s0b"]["assessments"][0]["matched_side"] == "left"


def test_empty_mask_and_duplicate_same_side_do_not_fabricate_two_sides():
    empty = np.zeros((100, 100), dtype=bool)
    left = empty.copy()
    left[20:81, 20] = True
    candidates = [{"pixel_points": [[20, y] for y in range(20, 81, 10)]},
                  {"pixel_points": [[20, y] for y in range(20, 81, 10)]}]
    thresholds = {"row_distance_px_max": 5, "min_visible_overlap_rows": 5,
                  "min_paint_row_recall": .5, "min_conditional_alignment": .8}
    unknown = assess_methods(candidates, {"s0b": [0]}, empty, empty,
                             thresholds=thresholds)
    assert unknown["s0b"]["matched_sides"] == []
    same = assess_methods(candidates, {"s0b": [0, 1]}, left, empty,
                          thresholds=thresholds)
    assert same["s0b"]["matched_sides"] == ["left"]
    assert same["s0b"]["duplicate_side_candidate_count"] == 1
    with pytest.raises(ValueError, match="invalid frozen candidate index"):
        assess_methods(candidates, {"s0b": [0, 0]}, left, empty,
                       thresholds=thresholds)


def test_out_of_bounds_candidate_fails_closed():
    mask = np.zeros((100, 100), dtype=bool)
    thresholds = {"row_distance_px_max": 5, "min_visible_overlap_rows": 5,
                  "min_paint_row_recall": .5, "min_conditional_alignment": .8}
    with pytest.raises(ValueError, match="outside image"):
        assess_methods([{"pixel_points": [[101, 20], [101, 30]]}],
                       {"s0b": [0]}, mask, mask, thresholds=thresholds)
