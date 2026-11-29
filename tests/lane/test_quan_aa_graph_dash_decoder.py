"""AA graph decoder must use only visible probability support and fail closed."""

import numpy as np
import pytest

from scripts.quan_aa_graph_dash_decoder import decode_proposals


def test_rejects_invalid_probability_or_search_params():
    probability = np.zeros((288, 800), dtype=np.float32)
    with pytest.raises(ValueError):
        decode_proposals(np.full_like(probability, np.nan))
    with pytest.raises(ValueError):
        decode_proposals(probability, max_gap_rows=999)
    with pytest.raises(ValueError):
        decode_proposals(probability, curvature_penalty=7)


def test_no_visible_support_returns_no_candidate():
    assert decode_proposals(np.zeros((288, 800), dtype=np.float32)) == []


def test_continuous_visible_support_remains_in_original_image():
    probability = np.zeros((288, 800), dtype=np.float32)
    for y in range(145, 288):
        x_left = int(360 - 0.4 * (y - 145))
        x_right = int(450 + 0.4 * (y - 145))
        probability[y, x_left-3:x_left+4] = 1
        probability[y, x_right-3:x_right+4] = 1
    candidates = decode_proposals(probability)
    assert len(candidates) == 2
    for item in candidates:
        assert item["visible_support_components"] == 1
        assert item["observed_y_range"][0] >= 280
        assert item["observed_y_range"][1] <= 589
        assert all(0 <= x < 1640 and 0 <= y < 590 for x, y in item["pixel_points"])
