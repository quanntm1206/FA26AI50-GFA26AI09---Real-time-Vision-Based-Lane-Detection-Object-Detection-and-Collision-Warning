"""Long dashed-gap continuation must remain image-only and bounded."""

import numpy as np

from scripts.quan_z_roadline_decoder_v2 import decode_proposals


def test_long_dashed_gap_is_linked_without_coordinate_extrapolation():
    mask = np.zeros((590, 1640), dtype=np.float32)
    for y in list(range(250, 306)) + list(range(450, 590)):
        x = round(440 + .65 * (590-y))
        mask[y, x-3:x+4] = 1
    candidates = decode_proposals(mask)
    assert any(row["observed_y_range"][0] <= 255
               and row["observed_y_range"][1] >= 580 for row in candidates)
    assert all(0 <= x < 1640 and 0 <= y < 590
               for row in candidates for x, y in row["pixel_points"])
