import numpy as np

from geodepth.perception.vehicle_type import HEADS, VehicleTypeClassifier, crop_box


class _FakeProbs:
    def __init__(self, v):
        self.data = v


class _FakeResult:
    def __init__(self, v):
        self.probs = _FakeProbs(v)


class _FakeModel:
    def __init__(self, n):
        self.n = n

    def __call__(self, crops, **kw):
        return [_FakeResult(np.eye(self.n)[0]) for _ in crops]


def _clf():
    c = VehicleTypeClassifier.__new__(VehicleTypeClassifier)
    c.min_box_height_px = 48
    c.device = "cpu"
    c.models = {"car": _FakeModel(4), "truck": _FakeModel(4)}
    return c


def test_small_box_and_no_head_return_none():
    img = np.zeros((375, 1242, 3), np.uint8)
    out = _clf().classify(img, [[0, 0, 50, 30], [0, 0, 100, 100], [10, 10, 80, 120]], ["car", None, "truck"])
    assert out[0] is None and out[1] is None
    assert set(out[2]) == set(HEADS["truck"]) and abs(sum(out[2].values()) - 1) < 1e-6


def test_crop_clips_to_image():
    img = np.zeros((100, 200, 3), np.uint8)
    assert crop_box(img, [-10, -10, 50, 60]).shape == (60, 50, 3)
    assert crop_box(img, [300, 300, 400, 400]).size == 0
