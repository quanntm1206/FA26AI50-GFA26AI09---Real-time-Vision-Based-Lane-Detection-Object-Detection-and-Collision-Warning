import numpy as np

from geodepth.depth.disnet import DisNet, disnet_features


def _rows(n, split, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        z = rng.uniform(5, 60)
        h = 700 * 1.5 / z
        out.append({"box_h": h, "box_w": 1.6 * h, "img_w": 1242, "img_h": 375, "fy": 700.0, "fx": 700.0,
                    "broad_class": "car", "hwl": [1.5, 1.6, 4.0], "gt_nearest_m": z, "split_day": split})
    return out


def test_features_shape():
    f = disnet_features(_rows(1, "train", 0)[0], {"car": (1.5, 1.6, 4.0)})
    assert f.shape == (6,)


def test_disnet_learns_inverse_height():
    tr = _rows(400, "train", 1) + _rows(50, "holdout", 2)
    m = DisNet(epochs=200, seed=17)
    m.fit(tr)
    te = _rows(50, "val", 3)
    z, s = m.predict(te)
    gt = np.array([r["gt_nearest_m"] for r in te])
    assert np.mean(np.abs(z - gt) / gt) < 0.1 and np.all(s > 0)


def test_ignores_non_eval_and_nonpositive_gt_rows():
    tr = _rows(300, "train", 1) + _rows(50, "holdout", 2)
    bad = _rows(20, "train", 5)
    for r in bad[:10]:
        r["gt_nearest_m"] = -3.0
    for r in bad[10:]:
        r["eval_vehicle"] = False
    m = DisNet(epochs=50, seed=17)
    m.fit(tr + bad)
    z, _ = m.predict(_rows(5, "val", 3))
    assert np.all(np.isfinite(z))
