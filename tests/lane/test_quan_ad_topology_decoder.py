"""AD topology decoder must stay RGB-only, bounded and fail closed."""

import numpy as np
import pytest

from scripts.quan_ad_topology_decoder import decode_proposals


def test_empty_probabilities_abstain_for_both_methods():
    probability = np.zeros((3, 288, 800), dtype=np.float32)
    assert decode_proposals(probability, method="component_anchor") == []
    assert decode_proposals(probability, method="component_link") == []


def test_invalid_protocol_or_nonfinite_probability_rejected():
    probability = np.zeros((3, 288, 800), dtype=np.float32)
    with pytest.raises(ValueError):
        decode_proposals(probability, method="unsupported")
    with pytest.raises(ValueError):
        decode_proposals(probability, method="component_anchor", max_gap_rows=999)
    probability[1, 200, 400] = np.nan
    with pytest.raises(ValueError):
        decode_proposals(probability, method="component_anchor")


def test_visible_component_retains_original_coordinates_and_no_warning():
    probability = np.zeros((3, 288, 800), dtype=np.float32)
    for y in range(185, 288):
        probability[1, y, 360-y//4-3:360-y//4+4] = 0.9
        probability[2, y, 430+y//4-3:430+y//4+4] = 0.9
    for method in ("component_anchor", "component_link"):
        candidates = decode_proposals(probability, method=method)
        assert {candidate["source_side"] for candidate in candidates} == {"left", "right"}
        for candidate in candidates:
            assert candidate["numeric_ready"] is False
            assert candidate["warning_enabled"] is False
            assert candidate["max_unsupported_gap_rows"] == 0
            assert all(0 <= x < 1640 and 0 <= y < 590
                       for x, y in candidate["pixel_points"])
