"""exp/range-v7: Kalman TTC filter (ttc.filter) and the body-type height switch (range.vehicle_type)."""

import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adas import config as C  # noqa: E402

CFG = C.load_config()
C.add_import_paths(CFG)
FY = 720.0


def _cfg(filt):
    c = copy.deepcopy(CFG)
    c["ttc"]["filter"] = filt
    return c


def _boxes(z0, v, n, noise_px, seed=0, H=1.5, W=1.8):
    rng = np.random.default_rng(seed)
    z = z0 - v * np.arange(n) / CFG["ttc"]["fps"]
    h = FY * H / z + rng.normal(0, noise_px, n)
    w = FY * W / z + rng.normal(0, noise_px, n)
    return z, h, w


def _run(cfg, z, h, w, tid=1):
    from adas.range_ttc import RangeTTC

    rt = RangeTTC(cfg, FY)
    return [
        rt.update(f, [{"track_id": tid, "cls": "car", "box": [0, 0, w[f], h[f]]}])[
            0
        ].copy()
        for f in range(len(h))
    ]


def test_defaults():
    assert CFG["ttc"]["filter"] == "ekf_h"  # default since 2026-11-09 (user decision after v8)
    assert not CFG["range"]["vehicle_type"]["enabled"]


def test_ekf_h_tracks_ttc_and_is_steadier_than_ls5():
    z, h, w = _boxes(40.0, 10.0, 30, noise_px=1.5)
    true = z / 10.0
    out = {f: _run(_cfg(f), z, h, w) for f in ("ls5", "ekf_h")}
    ttc = {
        f: np.array([o["ttc_s"] if o["ttc_s"] is not None else np.nan for o in v])
        for f, v in out.items()
    }
    tail = slice(15, 30)
    err = {f: np.nanmean(np.abs(ttc[f][tail] - true[tail]) / true[tail]) for f in ttc}
    assert err["ekf_h"] < 0.15
    jit = {f: np.nanstd(np.diff(1 / ttc[f][tail])) for f in ttc}
    assert jit["ekf_h"] < jit["ls5"]


def test_ekf_h_levels_and_receding():
    z, h, w = _boxes(12.0, 10.0, 11, noise_px=0.0)  # ends at ~0.2 s -> Critical
    assert _run(_cfg("ekf_h"), z, h, w)[-1]["level"] == 2
    z, h, w = _boxes(20.0, -5.0, 15, noise_px=0.0)  # moving away
    o = _run(_cfg("ekf_h"), z, h, w)[-1]
    assert o["ttc_s"] is None and o["level"] == 0


def test_vehicle_type_height_overrides_prior():
    from adas.range_ttc import RangeTTC

    rt = RangeTTC(CFG, FY)
    o = {"track_id": 9, "cls": "car", "box": [0, 0, 50, 60]}
    base = rt.update(0, [dict(o)])[0]["z_m"]
    assert rt._height(dict(o, H_type_m=1.8)) == 1.8
    mix = rt._height(dict(o, vtype_mix=(1.8, 0.5)))
    assert rt.priors["car"] < mix < 1.8
    assert base == FY * rt.priors["car"] / 60
