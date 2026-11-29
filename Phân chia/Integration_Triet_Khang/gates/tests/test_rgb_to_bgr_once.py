"""_rgb_to_bgr: cv2 path + single-entry identity cache."""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np

GATES = Path(__file__).resolve().parents[1]
PKG = GATES.parent
RUNTIME = PKG / "runtime"
REPO = PKG.parents[1]
sys.path[:0] = [
    str(REPO),
    str(REPO / "src"),
    str(REPO / "object_rv2" / "parallel_pipeline"),
    str(PKG / "machine"),
    str(RUNTIME),
    str(GATES),
]

import parallel_perception as PP  # noqa: E402


def test_rgb_to_bgr_matches_numpy_and_contiguous():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
    expected = np.ascontiguousarray(img[..., ::-1])
    out = PP._rgb_to_bgr(img)
    assert out.dtype == np.uint8
    assert out.flags["C_CONTIGUOUS"]
    assert np.array_equal(out, expected)


def test_rgb_to_bgr_cache_hit_same_object():
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    img[..., 0] = 1
    a = PP._rgb_to_bgr(img)
    b = PP._rgb_to_bgr(img)
    assert a is b


def test_rgb_to_bgr_different_object_new_result():
    a_in = np.zeros((4, 4, 3), dtype=np.uint8)
    a_in[..., 0] = 10
    b_in = np.zeros((4, 4, 3), dtype=np.uint8)
    b_in[..., 0] = 10
    a = PP._rgb_to_bgr(a_in)
    b = PP._rgb_to_bgr(b_in)
    assert a is not b
    assert np.array_equal(a, b)


def test_rgb_to_bgr_non_3channel_matches_old():
    img = np.arange(16, dtype=np.uint8).reshape(4, 4)
    expected = np.ascontiguousarray(img[..., ::-1])
    out = PP._rgb_to_bgr(img)
    assert np.array_equal(out, expected)


def test_rgb_to_bgr_concurrent_same_object():
    img = np.random.default_rng(1).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    results: list[np.ndarray] = []
    barrier = threading.Barrier(3)

    def worker():
        barrier.wait()
        results.append(PP._rgb_to_bgr(img))

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 3
    assert all(np.array_equal(results[0], r) for r in results)
    assert all(r is results[0] for r in results)
