import math

import numpy as np

from geodepth.depth.base import register
from geodepth.depth.ensemble import Ensemble
from geodepth.depth.fusion import ground_contact_z, inverse_variance


def test_inverse_variance_weights():
    z, s, why = inverse_variance([10.0, 20.0], [1.0, 1e3])
    assert why == "OK" and abs(z - 10.0) < 1e-3 and s < 1.0 + 1e-9


def test_disagreement_returns_tightest():
    z, s, why = inverse_variance([10.0, 30.0], [1.0, 2.0])
    assert why == "CUE_DISAGREEMENT_3SIGMA" and z == 10.0


def test_no_cue():
    z, s, why = inverse_variance([float("nan")], [1.0])
    assert why == "NO_CUE" and math.isnan(z)


def test_ground_contact_above_horizon_nan():
    z, s = ground_contact_z({"bbox_xyxy": [0, 0, 10, 100], "fy": 700.0, "cy": 180.0})
    assert math.isnan(z)


def test_ground_contact_value():
    z, s = ground_contact_z({"bbox_xyxy": [0, 150, 10, 237.75], "fy": 700.0, "cy": 180.0}, camera_height_m=1.65)
    assert abs(z - 700 * 1.65 / 57.75) < 1e-9 and s > 0


@register("fixed_test")
class _Fixed:
    def __init__(self, values=(10.0,), sig=1.0):
        self.values, self.sig = list(values), sig

    def fit(self, rows):
        pass

    def predict(self, rows):
        return np.array(self.values[: len(rows)], float), np.full(len(rows), self.sig)

    def state(self):
        return {}


def test_ensemble_geometric_mean_and_nan_propagates():
    e = Ensemble(members=[{"method": "fixed_test", "values": [10.0, float("nan")]},
                          {"method": "fixed_test", "values": [40.0, 5.0]}])
    e.fit([])
    z, s = e.predict([{}, {}])
    assert math.isclose(z[0], 20.0) and math.isnan(z[1]) and s[0] > 0


def test_fusion_skips_ground_cue_for_boxes_touching_image_edge_not_gt_truncation():
    from geodepth.depth.fusion import FusedRange
    f = FusedRange(primary={"method": "fixed_test", "values": [100.0, 100.0], "sig": 1e6})
    f.fit([])
    base = {"fy": 700.0, "cy": 180.0, "img_w": 1242, "img_h": 375, "truncated": 0.9}
    inside = dict(base, bbox_xyxy=[100, 150, 200, 237.75])
    at_edge = dict(base, bbox_xyxy=[0, 150, 100, 237.75], truncated=0.0)
    z, _ = f.predict([inside, at_edge])
    assert abs(z[0] - 700 * 1.65 / 57.75) < 0.5   # GT truncation ignored -> ground cue used
    assert z[1] == 100.0                           # edge-touching box -> ground cue skipped
