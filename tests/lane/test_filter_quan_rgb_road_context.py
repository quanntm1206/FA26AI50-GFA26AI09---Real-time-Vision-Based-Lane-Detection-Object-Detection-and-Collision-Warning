"""S1 paintness uses RGB only; bad/insufficient context must abstain."""

import numpy as np

from scripts.filter_quan_rgb_road_context import (calibrate_road_context,
                                                  score_candidate_context)


def _candidate(x, ys=range(300, 340, 8)):
    return {"pixel_points": [[x, y] for y in ys]}


def test_gray_road_side_keeps_boundary_but_green_both_sides_rejects():
    rgb = np.full((400, 600, 3), (180, 180, 180), dtype=np.uint8)
    rgb[:, 360:] = (80, 180, 70)  # saturated green beyond road edge
    thresholds = calibrate_road_context(rgb)
    edge = score_candidate_context(rgb, _candidate(355), thresholds)
    terrain = score_candidate_context(rgb, _candidate(450), thresholds)
    assert edge["accepted"] is True
    assert terrain["accepted"] is False
    assert edge["roadlike_fraction"] >= 0.6
    assert terrain["roadlike_fraction"] == 0.0


def test_fewer_than_five_valid_points_abstains():
    rgb = np.full((400, 600, 3), 170, dtype=np.uint8)
    thresholds = calibrate_road_context(rgb)
    result = score_candidate_context(rgb, _candidate(300, [300, 308, 316, 324]),
                                     thresholds)
    assert result["accepted"] is False
    assert result["reason_code"] == "INSUFFICIENT_CONTEXT_POINTS"
