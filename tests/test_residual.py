import numpy as np

from geodepth.depth.residual import N_FEATURES, ResidualCorrector, residual_features


def _rows(n, split, seed):
    """Two body shapes the class prior cannot tell apart: wide boxes are tall vehicles (1.9 m), narrow are 1.45 m."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        z = rng.uniform(5, 60)
        wide = rng.random() < 0.5
        h_true = 1.9 if wide else 1.45
        box_h = 700 * h_true / z
        box_w = box_h * (2.0 if wide else 1.2)
        out.append({"box_h": box_h, "box_w": box_w, "bbox_xyxy": [600, 150, 600 + box_w, 150 + box_h],
                    "img_w": 1242, "img_h": 375, "fy": 700.0, "fx": 700.0, "broad_class": "car", "kitti_class": "Car",
                    "hwl": [h_true, 1.6, 4.0], "gt_nearest_m": z, "split_day": split, "type_probs": None, "head": "car"})
    return out


def test_feature_vector_uses_only_observables():
    r = _rows(1, "train", 0)[0]
    r["truncated"], r["occluded"] = 0.9, 3  # GT-only fields must not change the features
    f0 = residual_features(r, 20.0)
    r["truncated"], r["occluded"] = 0.0, 0
    r["type_probs"] = {"low": 0.7, "minibus_van": 0.1, "pickup": 0.0, "tall": 0.2}
    f1 = residual_features(r, 20.0)
    assert f0.shape == f1.shape == (N_FEATURES,) and f0[-1] == 0 and f1[-1] == 1
    assert np.allclose(f0[:-5], f1[:-5])


def test_edge_touch_flag():
    r = _rows(1, "train", 0)[0]
    r["bbox_xyxy"] = [0.0, 150, 100, 250]
    assert residual_features(r, 20.0)[5] == 1.0


def test_residual_learns_bias_from_box_shape():
    rows = _rows(800, "train", 1) + _rows(150, "holdout", 2)
    b = ResidualCorrector(base={"method": "a_type_prior", "min_count": 1}, epochs=300, seed=17)
    b.fit(rows)
    te = _rows(200, "val", 3)
    zb, sb = b.predict(te)
    za, _ = b.base.predict(te)
    gt = np.array([r["gt_nearest_m"] for r in te])
    assert np.mean(np.abs(zb - gt) / gt) < 0.5 * np.mean(np.abs(za - gt) / gt)
    assert np.all(sb > 0)


def test_abstains_where_base_abstains():
    rows = _rows(200, "train", 1) + _rows(50, "holdout", 2)
    b = ResidualCorrector(base={"method": "a_type_prior", "min_count": 1}, epochs=20, seed=17)
    b.fit(rows)
    te = _rows(3, "val", 4)
    te[1]["broad_class"] = "unknown"
    z, _ = b.predict(te)
    assert np.isnan(z[1]) and np.isfinite(z[0]) and np.isfinite(z[2])


def test_residual_ignores_nonpositive_gt():
    rows = _rows(200, "train", 1) + _rows(50, "holdout", 2)
    rows[0]["gt_nearest_m"] = -1.0
    b = ResidualCorrector(base={"method": "a_type_prior", "min_count": 1}, epochs=20, seed=17)
    b.fit(rows)
    z, _ = b.predict(_rows(3, "val", 4))
    assert np.all(np.isfinite(z))


def test_camera_features_invariant_to_intrinsics():
    """Same object seen by two cameras (different fy, cy): camera-normalised features must match."""
    r1 = _rows(1, "train", 0)[0]
    r1.update({"fy": 700.0, "fx": 700.0, "cy": 180.0, "cx": 600.0})
    k = 720.0 / 700.0
    x1, y1, x2, y2 = r1["bbox_xyxy"]
    r2 = dict(r1, fy=720.0, fx=720.0, cy=172.0, cx=610.0, box_h=r1["box_h"] * k, box_w=r1["box_w"] * k,
              bbox_xyxy=[610 + (x1 - 600) * k, 172 + (y1 - 180) * k, 610 + (x2 - 600) * k, 172 + (y2 - 180) * k])
    f1 = residual_features(r1, 20.0, mode="camera")
    f2 = residual_features(r2, 20.0, mode="camera")
    assert np.allclose(f1, f2, atol=1e-9)


def test_shape_features_ignore_vertical_position():
    r1 = _rows(1, "train", 0)[0]
    r1.update({"fy": 700.0, "fx": 700.0, "cy": 180.0, "cx": 600.0, "box_h": 40.0, "box_w": 60.0,
               "bbox_xyxy": [600.0, 150.0, 660.0, 190.0]})
    r2 = dict(r1, bbox_xyxy=[600.0, 190.0, 660.0, 230.0])  # same box shifted down, still inside the image
    assert np.allclose(residual_features(r1, 20.0, mode="shape"), residual_features(r2, 20.0, mode="shape"))


def test_shape_features_invariant_to_focal_length():
    r1 = _rows(1, "train", 0)[0]
    r1.update({"fy": 700.0, "fx": 700.0, "cy": 180.0, "cx": 600.0})
    k = 720.0 / 700.0
    r2 = dict(r1, fy=720.0, fx=720.0, box_h=r1["box_h"] * k, box_w=r1["box_w"] * k)
    assert np.allclose(residual_features(r1, 20.0, mode="shape"), residual_features(r2, 20.0, mode="shape"))


def test_type_probs_can_be_disabled_for_ablation():
    r = _rows(1, "train", 0)[0]
    r["type_probs"] = {"low": 0.7, "minibus_van": 0.1, "pickup": 0.0, "tall": 0.2}
    f = residual_features(r, 20.0, mode="shape", use_type_probs=False)
    assert np.all(f[-5:] == 0)
