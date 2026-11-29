"""Synthetic decoder and fail-closed coordinate tests."""

import numpy as np
import pytest

from scripts.quan_z_roadline_decoder import decode_proposals, select_nearest_center


def test_decoder_recovers_two_curved_markings_from_binary_mask():
    height, width = 590, 1640
    mask = np.zeros((height, width), dtype=np.float32)
    for y in range(180, 590):
        for x in (round(350 + .0018 * (y-300)**2),
                  round(1100 - .0015 * (y-300)**2)):
            mask[y, x-3:x+4] = 1
    candidates = decode_proposals(mask)
    assert len(candidates) >= 2
    assert len(select_nearest_center(candidates)) == 2
    assert all(0 <= x < width and 0 <= y < height
               for row in candidates for x, y in row["pixel_points"])


def test_decoder_does_not_invent_empty_or_invalid_mask():
    assert decode_proposals(np.zeros((288, 800), dtype=np.float32)) == []
    invalid = np.zeros((288, 800), dtype=np.float32)
    invalid[0, 0] = np.nan
    with pytest.raises(ValueError):
        decode_proposals(invalid)
