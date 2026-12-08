"""v12 part C helpers: acceptance rule, cluster bootstrap on per-row values, TTC metrics, time-based LS5, ByteTrack wrapper, track filters."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest

from dtt.v12 import evalkit as EK


def test_decide_labels():
    d = EK.decide
    assert (
        d(-0.01, -0.002, 0.005)["label"] == "accuracy"
        and d(-0.01, -0.002, 0.005)["adopted"]
    )
    assert (
        d(-0.01, 0.003, 0.005)["label"] == "non-inferior"
        and d(-0.01, 0.003, 0.005)["adopted"]
    )
    assert (
        d(-0.01, 0.005, 0.005)["label"] == "repetition"
        and not d(-0.01, 0.005, 0.005)["adopted"]
    )
    assert (
        d(0.0, -0.1, 0.005)["label"] == "no KITTI gain"
        and not d(0.0, -0.1, 0.005)["adopted"]
    )
    assert d(0.001, -0.1, 0.005)["label"] == "no KITTI gain"
    assert (
        d(-0.01, None, 0.005)["label"] == "not scored"
        and d(-0.01, None, 0.005)["adopted"] is None
    )
    assert d(float("nan"), 0.0, 0.005)["label"] == "not scored"


def test_mean_ci_clusters():
    rng = np.random.RandomState(0)
    cl = np.repeat(np.arange(20), 10)
    v = rng.normal(1.0, 0.1, 200)
    r = EK.mean_ci(v, cl, 300, 17)
    assert (
        r["lo"] < r["est"] < r["hi"]
        and abs(r["est"] - v.mean()) < 1e-12
        and r["n_clusters"] == 20
    )
    assert EK.mean_ci(v, cl, 300, 17) == r  # deterministic


def test_mid_values_exact_rate_is_zero():
    ttc = np.array([2.0, 5.0, 9.0])
    r = 1.0 / ttc
    assert np.allclose(EK.mid_values(r, ttc), 0.0, atol=1e-9)
    assert EK.mid_values(np.array([0.0]), np.array([5.0]))[0] > 0


def test_ttc_summary_and_paired():
    ttc = np.tile([1.0, 2.0, 4.0, 8.0, 12.0], 6)
    cl = np.repeat(np.arange(6), 5)
    a = pd.DataFrame(
        dict(tid=cl, fidx=np.tile(np.arange(5), 6), ttc=ttc, r_raw=1 / ttc, cl=cl)
    )  # perfect
    b = a.assign(r_raw=1 / ttc * 1.3)
    sa = EK.ttc_summary(a, 10.0, n_boot=50)
    assert (
        sa["mid"]["est"] < 1e-6 and sa["n"] == 24 and sa["n_gt_rows"] == 24
    )  # 12 s row is outside (dt, 10]
    assert (
        sa["bins"]["6-20"]["n"] == 12
    )  # bins use every approaching row (no max_ttc cut)
    p = EK.paired_mid(a, b, ["tid", "fidx"], 10.0, n_boot=50)
    assert p["est"] < 0 and p["hi"] < 0 and p["n"] == 24


def test_window_lst_matches_ls_on_uniform_time_and_handles_uneven_dt():
    ttc, t = 4.0, 0.0
    # box height grows as 1/(1 - t/ttc): ln h' = -ln(1 - t/ttc), rate at t_end = 1/(ttc - t_end)
    ls = EK.WindowLSt(5)
    ts = [0.0, 0.05, 0.15, 0.20, 0.30]  # uneven times, consecutive frame indices
    out = None
    for i, tt in enumerate(ts):
        out = ls.step(i, 100.0 / (1 - tt / ttc), tt)
    assert out is not None
    assert (
        abs(out - 1 / (ttc - ts[-1])) < 0.02
    )  # constant-speed closing: LS5 + end-point correction recovers ~1/TTC
    ls2 = EK.WindowLSt(5)
    assert ls2.step(0, 100.0, 0.0) is None
    assert [ls2.step(i, 100.0, 0.1 * i) for i in (2, 3, 4, 5)][
        -1
    ] is None  # frame gap -> no estimate


def test_bytetrack_wrapper_keeps_ids():
    pytest.importorskip("ultralytics")
    frames = []
    for i in range(12):
        x = 100 + 5 * i
        frames.append(
            (
                f"k{i}",
                np.array([[x, 200, x + 80, 280], [600, 300, 700, 420]], float),
                np.array([0.9, 0.8]),
                np.array([2.0, 2.0]),
            )
        )
    df = EK.track_frames(frames)
    ids = df.groupby("id").size()
    assert len(ids) == 2 and (ids >= 10).all()
    assert df.fidx.max() == 11
    df2 = EK.track_frames(frames)  # fresh tracker per call: same ids (reset)
    assert sorted(df.id.unique()) == sorted(df2.id.unique())


def _track(n=30, ttc0=6.0, dt=0.1, w0=60.0, h0=60.0):
    rows = []
    for i in range(n):
        t = i * dt
        s = 1.0 / (1.0 - t / ttc0)
        w, h = w0 * s, h0 * s
        rows.append(
            dict(
                fidx=i,
                t=t,
                x1=300 - w / 2,
                y1=300 - h / 2,
                x2=300 + w / 2,
                y2=300 + h / 2,
                cls="Car",
                logz=np.nan,
                sig=np.nan,
            )
        )
    return pd.DataFrame(rows)


def test_run_track_methods_recovers_constant_closing():
    g = _track()
    ekf_p = dict(
        sigma_e=1.5,
        sigma_a=10.0,
        sigma_l0=0.05,
        sigma_r0=0.5,
        sa_min=0.02,
        sa_max=1.0,
        gate_nis=9.0,
        max_skips=3,
        max_jump=1.3,
        max_gap_s=0.25,
        max_rT=0.5,
    )
    specs = {
        "T0": dict(kind="box_ratio"),
        "T1": dict(kind="ls", n=5),
        "T2": dict(kind="ekf", p=ekf_p),
    }
    out = EK.run_track_methods(g, specs, ekf_p, 700.0, {"Car": 1.6}, {}, 5, 10.0, 9.0)
    ttc_end = 6.0 - g.t.iloc[-1]
    for m in specs:
        v = out[m][-1]
        assert abs(1 / v - ttc_end) < 0.35, (m, 1 / v, ttc_end)
    assert math.isnan(out["T2"][0]) and math.isnan(
        out["T0"][0]
    )  # no estimate before the first pair / min_age
