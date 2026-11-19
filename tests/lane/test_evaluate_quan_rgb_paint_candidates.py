"""Side-conditioned CARLA paint evaluation is diagnostic, not physical GT."""

import numpy as np

from scripts.evaluate_quan_rgb_paint_candidates import classify_paint_alignment


def test_clear_left_match_is_not_legal_or_metric_evidence() -> None:
    left = np.zeros((20, 20), dtype=bool)
    right = np.zeros((20, 20), dtype=bool)
    left[5:15, 3] = True
    right[5:15, 17] = True
    points = [[3, y] for y in range(5, 15)]
    result = classify_paint_alignment(points, left, right, max_distance_px=2,
                                      min_points=10, min_fraction=0.5)
    assert result["matched_side"] == "left"
    assert result["physical_ground_truth"] is False


def test_ambiguous_or_short_candidate_abstains() -> None:
    left = np.zeros((20, 20), dtype=bool)
    right = np.zeros((20, 20), dtype=bool)
    left[5:15, 5] = True
    right[5:15, 7] = True
    ambiguous = classify_paint_alignment([[6, y] for y in range(5, 15)], left, right,
                                         max_distance_px=2, min_points=10, min_fraction=0.5)
    assert ambiguous["matched_side"] == "unknown"
    short = classify_paint_alignment([[5, 8]], left, right,
                                     max_distance_px=2, min_points=10, min_fraction=0.5)
    assert short["matched_side"] == "unknown"
