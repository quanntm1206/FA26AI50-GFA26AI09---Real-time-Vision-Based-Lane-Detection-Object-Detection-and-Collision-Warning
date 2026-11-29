"""AB direct row trace and RGB-only decoder guardrails."""

import numpy as np
import pytest

from scripts.evaluate_quan_ab_oracle import _fit
from scripts.quan_ab_component_trace_decoder import decode_proposals


def test_direct_row_trace_does_not_require_unseen_span_extrapolation():
    mask = np.zeros((590, 1640), dtype=bool)
    for y in range(320, 350):
        mask[y, 500 + y - 320] = True
    candidate = _fit(mask, degree=0, min_rows=8)
    assert candidate is not None
    assert candidate["observed_y_range"] == [320.0, 349.0]
    assert len(candidate["pixel_points"]) == 30


def test_no_proposal_without_visible_probability():
    assert decode_proposals(np.zeros((288, 800), dtype=np.float32)) == []


def test_invalid_component_config_rejected():
    probability = np.zeros((288, 800), dtype=np.float32)
    with pytest.raises(ValueError):
        decode_proposals(probability, spline_degree=2)
    with pytest.raises(ValueError):
        decode_proposals(probability, max_gap_rows=999)
