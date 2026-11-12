import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import load_config
from dtt.v11 import baselines as B


def test_point_metrics_known():
    g = np.array([10.0, 20.0])
    p = np.array([11.0, 18.0])
    m = B.point_metrics(p, g)
    assert np.isclose(m["abs_rel"], (0.1 + 0.1) / 2)
    assert np.isclose(m["sq_rel"], (1 / 10 + 4 / 20) / 2)
    assert np.isclose(m["rmse"], np.sqrt((1 + 4) / 2))
    assert np.isclose(m["rmse_log"], np.sqrt((np.log(1.1) ** 2 + np.log(0.9) ** 2) / 2))
    assert m["d1"] == m["d2"] == m["d3"] == 1.0 and m["n"] == 2
    m2 = B.point_metrics(
        np.array([10.0 * 1.3]), np.array([10.0])
    )  # ratio 1.3: fails 1.25, passes 1.25^2
    assert (m2["d1"], m2["d2"], m2["d3"]) == (0.0, 1.0, 1.0)


def test_bins():
    assert B.bin_of([0.5, 9.99, 10, 19.9, 20, 39.9, 40, 80]).tolist() == [
        "0-10",
        "0-10",
        "10-20",
        "10-20",
        "20-40",
        "20-40",
        "40+",
        "40+",
    ]


def test_cluster_ci_covers_and_is_deterministic():
    rng = np.random.RandomState(0)
    n_clu, per = 200, 5
    clusters = np.repeat(np.arange(n_clu), per)
    gt = rng.uniform(5, 50, n_clu * per)
    pred = gt * np.exp(rng.normal(0, 0.1, gt.size))
    a = B.cluster_ci(pred, gt, clusters, 300, 17)
    b = B.cluster_ci(pred, gt, clusters, 300, 17)
    assert a == b
    assert a["abs_rel"]["lo"] < a["abs_rel"]["est"] < a["abs_rel"]["hi"]
    assert np.isclose(a["abs_rel"]["est"], B.point_metrics(pred, gt)["abs_rel"])
    assert np.isclose(a["rmse"]["est"], B.point_metrics(pred, gt)["rmse"])


def test_paired_ci_sign_and_zero():
    rng = np.random.RandomState(1)
    clusters = np.repeat(np.arange(300), 4)
    gt = rng.uniform(5, 60, clusters.size)
    good = gt * np.exp(rng.normal(0, 0.05, gt.size))
    bad = gt * np.exp(rng.normal(0, 0.20, gt.size))
    d = B.paired_ci(good, bad, gt, clusters, 400, 17, metrics=("abs_rel", "rmse"))
    assert d["abs_rel"]["hi"] < 0 and d["rmse"]["hi"] < 0  # clearly better
    same = B.paired_ci(good, good, gt, clusters, 100, 17)["abs_rel"]
    assert same["est"] == same["lo"] == same["hi"] == 0.0


def test_fit_class_height_recovers_height():
    rng = np.random.RandomState(2)
    n = 400
    Hs = {"Car": 1.6, "Pedestrian": 1.75}
    df = pd.DataFrame(
        dict(type=rng.choice(list(Hs), n), fy=721.5, z=rng.uniform(5, 60, n))
    )
    df["box_h"] = df.fy * df.type.map(Hs) / df.z
    fit = B.fit_class_height(df, "z", ["Car", "Pedestrian"])
    assert all(np.isclose(fit[c], Hs[c]) for c in Hs)
    z = B.height_z(df.fy, df.box_h, df.type, fit)
    assert np.allclose(z, df.z)


def _boxes(n, cam_cy, rng):
    z = rng.uniform(8, 50, n)
    fy, cam_h = 720.0, 1.65
    y2 = cam_cy + fy * cam_h / z
    h = fy * 1.6 / z
    return pd.DataFrame(
        dict(fy=fy, cy=cam_cy, y1=y2 - h, y2=y2, img_h=375, cls="Car")
    ), z


def test_gp_offsets_guard_and_correction():
    cfg = load_config()
    rng = np.random.RandomState(3)
    det, _ = _boxes(300, 170.0, rng)
    H = {"Car": 1.6}
    # horizon shifted by +10 px in this synthetic camera: GP is biased; offset must be nonzero and the guard must switch it off
    det["y2"] += 10.0
    det["y1"] += 10.0
    off = B.gp_offsets(det, H, cfg, min_dets=200, min_box_h=25)
    ((k, v),) = off.items()
    assert v["used"] and v["n"] >= 200 and v["offset"] != 0.0
    off_small = B.gp_offsets(det.iloc[:50], H, cfg, min_dets=200, min_box_h=25)
    (v2,) = off_small.values()
    assert not v2["used"] and v2["offset"] == 0.0 and v2["n"] <= 50


def test_fuc_fit_and_apply_improves_on_noisy_prior():
    cfg = load_config()
    rng = np.random.RandomState(4)
    b, z = _boxes(2000, 170.0, rng)
    # true Car height varies per object (+-8%): V2-M with the class prior is noisy, GP is exact -> FUc should beat V2-M
    sc = np.exp(rng.normal(0, 0.08, len(z)))
    b["y1"] = b.y2 - 720.0 * 1.6 * sc / z
    H = {"Car": 1.6}
    off = B.gp_offsets(b, H, cfg, 200, 25)
    P = B.fit_fuc(b, z, H, off, cfg)
    pred = B.apply_fuc(b, H, off, P, cfg)
    v2m = B.height_z(b.fy, b.y2 - b.y1, b.cls, H)
    assert B.point_metrics(pred, z)["abs_rel"] < B.point_metrics(v2m, z)["abs_rel"]
    assert np.isfinite(pred).all()


def test_holdout_by_cluster_whole_clusters():
    clusters = np.repeat(np.arange(100), 3)
    m = B.holdout_by_cluster(clusters, 0.1, 17)
    assert m.sum() <= 30 and m.sum() >= 24
    for c in np.unique(clusters[m]):
        assert m[clusters == c].all()
    assert (m == B.holdout_by_cluster(clusters, 0.1, 17)).all()


def test_median_abs_rel_robust_to_outlier():
    g = np.array([10.0, 10.0, 10.0, 0.01])
    p = np.array([11.0, 11.0, 11.0, 10.0])
    m = B.point_metrics(p, g)
    assert np.isclose(m["med_abs_rel"], 0.1) and m["abs_rel"] > 100
