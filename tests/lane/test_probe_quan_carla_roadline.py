"""RoadLine/depth decoding must preserve raw CARLA channel and frame contracts."""

from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.probe_quan_carla_roadline import decode_depth_m, decode_roadline_mask, matched_frame


def test_roadline_uses_red_channel_not_blue() -> None:
    raw = bytes([24, 0, 0, 255, 0, 0, 24, 255])  # BGRA pixels
    assert decode_roadline_mask(raw, 2, 1).tolist() == [[False, True]]


def test_depth_uses_carla_rgb_base256_contract() -> None:
    raw = bytes([0, 0, 0, 255, 255, 255, 255, 255])  # BGRA; 0 m, 1000 m
    depth = decode_depth_m(raw, 2, 1)
    assert depth.shape == (1, 2)
    np.testing.assert_allclose(depth[0], [0.0, 1000.0], atol=1e-4)


def test_decode_rejects_bad_image_length() -> None:
    with pytest.raises(ValueError, match="raw image byte count"):
        decode_roadline_mask(bytes([0, 0, 24]), 1, 1)


def test_match_skips_stale_but_rejects_future_frame() -> None:
    q = Queue()
    q.put(SimpleNamespace(frame=3))
    q.put(SimpleNamespace(frame=4))
    assert matched_frame(q, 4).frame == 4
    q.put(SimpleNamespace(frame=6))
    with pytest.raises(RuntimeError, match="skipped frame 5"):
        matched_frame(q, 5)
