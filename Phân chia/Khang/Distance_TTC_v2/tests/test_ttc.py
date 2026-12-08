"""Synthetic check of both TTC methods. Run: python tests/test_ttc.py  (or pytest)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt import ttc as T  # noqa: E402

CFG = {
    "fps": 10.0,
    "window": 5,
    "max_ttc_s": 10.0,
    "warn_s": 2.7,
    "critical_s": 1.5,
    "min_closing_mps": 0.5,
}
FY, H = 721.5, 1.5


def series(v, z0=30.0, n=60):
    frames = np.arange(n)
    z = z0 - v * frames / CFG["fps"]
    return frames, z, FY * H / z


def test_approaching_5mps():
    frames, z, h = series(5.0)
    i = 20  # t = 2 s -> Z = 20 m -> TTC = 4 s
    assert abs(z[i] - 20.0) < 1e-9
    z_hat = T.z_from_box(FY, H, h)
    _, dd = T.ttc_from_depth(frames, z_hat, CFG)
    _, sc = T.ttc_from_scale(frames, h, z_hat, CFG)
    assert abs(dd[i] - 4.0) / 4.0 < 0.02, dd[i]
    assert abs(sc[i] - 4.0) / 4.0 < 0.02, sc[i]
    _, gt = T.ttc_from_depth(frames, z, CFG)
    assert abs(gt[i] - 4.0) < 1e-9


def test_receding_is_safe():
    frames, z, h = series(-5.0, z0=20.0)
    z_hat = T.z_from_box(FY, H, h)
    _, dd = T.ttc_from_depth(frames, z_hat, CFG)
    _, sc = T.ttc_from_scale(frames, h, z_hat, CFG)
    assert np.isnan(dd[10:]).all() and np.isnan(sc[10:]).all()
    assert (T.warning_level(dd, CFG) == 0).all() and (
        T.warning_level(sc, CFG) == 0
    ).all()


def test_warning_levels():
    assert list(T.warning_level([1.0, 2.0, 5.0, np.nan], CFG)) == [2, 1, 0, 0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
