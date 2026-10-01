"""Unseen inference compares frozen RGB rules without semantic input."""

import numpy as np

from scripts.associate_quan_rgb_proposals import CausalRgbSelector
from scripts.filter_quan_rgb_road_context import calibrate_road_context
from scripts.run_quan_rgb_unseen import select_unseen_candidates


def _candidate(x):
    return {"anchor_x_px": x, "pixel_points": [[x, y] for y in range(300, 340, 8)],
            "total_segment_length_px": 300, "lane_identity": "unknown"}


def test_context_gate_rejects_terrain_before_temporal_seed():
    rgb = np.full((400, 600, 3), 180, dtype=np.uint8)
    rgb[:, 360:] = (80, 180, 70)
    result = select_unseen_candidates(
        rgb, [_candidate(355), _candidate(450)], timestamp_ns=1,
        thresholds=calibrate_road_context(rgb), baseline=CausalRgbSelector(),
        context=CausalRgbSelector())
    assert result["baseline_selected_indices"] == [0, 1]
    assert result["context_selected_indices"] == [0]
    assert result["context_scores"][1]["reason_code"] == "ROAD_CONTEXT_NOT_SUPPORTED"
