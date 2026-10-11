import math

import numpy as np

from geodepth.depth.size_prior import ClassSizePrior, TypeAwareSizePrior, expected_height, fit_priors

BROAD = {"Car": "car", "Truck": "truck", "Pedestrian": "person"}


def _row(cls="Car", h3d=1.5, box_h=60.0, probs=None, head="car", fy=700.0, split="train"):
    return {"kitti_class": cls, "broad_class": BROAD[cls], "hwl": [h3d, 1.7, 4.0], "box_h": box_h,
            "box_w": box_h * 1.5, "fy": fy, "fx": fy, "type_probs": probs, "head": head, "split_day": split,
            "truncated": 0.0}


def test_fit_priors_mean_std():
    rows = [_row(h3d=h) for h in (1.4, 1.5, 1.6)]
    p = fit_priors(rows, lambda r: r["broad_class"], min_count=1)
    assert math.isclose(p["car"]["height_m"], 1.5)
    assert math.isclose(p["car"]["sigma_m"], np.std([1.4, 1.5, 1.6], ddof=1))


def test_expected_height_mixture():
    pri = {"car:low": {"height_m": 1.45, "sigma_m": 0.05}, "car:tall": {"height_m": 1.75, "sigma_m": 0.05}}
    mu, sd = expected_height({"low": 0.5, "tall": 0.5}, pri, "car")
    assert math.isclose(mu, 1.6) and math.isclose(sd, math.sqrt(0.05**2 + 0.15**2))


def test_type_prior_beats_class_prior_on_bimodal_heights():
    rows = []
    for _ in range(50):
        rows.append(_row(h3d=1.45, box_h=700 * 1.45 / 20, probs={"low": .9, "minibus_van": 0, "pickup": 0, "tall": .1}))
        rows.append(_row(h3d=1.80, box_h=700 * 1.80 / 20, probs={"low": .1, "minibus_van": 0, "pickup": 0, "tall": .9}))
    g1, a = ClassSizePrior(min_count=1), TypeAwareSizePrior(min_count=1)
    g1.fit(rows)
    a.fit(rows)
    zg, _ = g1.predict(rows)
    za, _ = a.predict(rows)
    assert np.mean(np.abs(za - 20) / 20) < 0.5 * np.mean(np.abs(zg - 20) / 20)


def test_fallbacks_small_box_no_probs_person():
    rows = [_row(h3d=1.5) for _ in range(30)] + [_row("Pedestrian", 1.7, head=None) for _ in range(30)]
    a = TypeAwareSizePrior(min_count=1)
    a.fit(rows)
    test = [_row(box_h=30.0, probs={"low": 1, "minibus_van": 0, "pickup": 0, "tall": 0}),
            _row(probs=None), _row("Pedestrian", 1.7, head=None)]
    z, s = a.predict(test)
    assert np.all(np.isfinite(z)) and np.all(s > 0)
    assert a.last_prior_keys == ["classes.car", "classes.car", "classes.person"]


def test_probs_for_unknown_labels_fall_back_to_class():
    rows = [_row(h3d=1.5) for _ in range(30)]
    a = TypeAwareSizePrior(min_count=1)
    a.fit(rows)  # no type priors fitted (probs None in train)
    z, _ = a.predict([_row(probs={"low": 1.0, "minibus_van": 0, "pickup": 0, "tall": 0})])
    assert np.isfinite(z[0]) and a.last_prior_keys == ["classes.car"]


def test_train_field_selects_fit_rows():
    rows = [_row(h3d=1.5) for _ in range(5)] + [_row(h3d=3.0, split="val") for _ in range(5)]
    for r in rows:
        r["split_paper"] = "train" if r["split_day"] == "val" else "val"
    g = ClassSizePrior(min_count=1, train_field="split_paper")
    g.fit(rows)
    assert math.isclose(g.priors["car"]["height_m"], 3.0)
