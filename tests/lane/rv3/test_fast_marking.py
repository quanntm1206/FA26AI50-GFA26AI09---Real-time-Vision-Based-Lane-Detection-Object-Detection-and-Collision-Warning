"""H2: the fast marking steps must be exactly the frozen RV2 reference (decision dicts and paint fractions)."""
import json

import numpy as np
import pytest

from adas_baselines.lane.rv2.paths import artifacts_root

ROOT = artifacts_root()
pytestmark = pytest.mark.skipif(not (ROOT / "du_town13x_oneshot_20261003").is_dir(), reason="artifact tree not available")


def _prm():
    sel = json.loads((ROOT / "do_marking_v6_20261003/marking_v6_selection_v6.json").read_text(encoding="utf-8"))
    return sel["params"]["c4"]


@pytest.mark.parametrize("tag", ["ClearNoon_r24", "WetCloudySunset_r265", "ClearNoon_r1132"])
def test_decide_and_paint_identical_on_frozen_strips(tag):
    from adas_baselines.lane.rv2 import c10
    from adas_baselines.lane.rv2 import marking_v5 as V
    from adas_baselines.lane.rv3.fast_marking import decide_and_paint
    z = np.load(ROOT / f"du_town13x_oneshot_20261003/s6_town13x_{tag}.npz")
    prm = _prm()
    n = 0
    for g, yl, st, xo in zip(z["gray"], z["yellow"], z["status"], z["xobs"]):
        st = str(st); xm = float(xo[1])
        ref_d = V.frame_decision_c2(g, yl, st, xm, prm, track=True)
        ref_f = c10.paint_fraction(g, xm, prm)
        d, f = decide_and_paint(g, yl, st, xm, prm)
        assert d == ref_d
        assert f == ref_f
        n += 1
    assert n > 400


def test_fast_strip_identical_to_frozen_s1_samples():
    import cv2
    from adas_baselines.lane.rv2 import marking_v5 as V
    from adas_baselines.lane.rv3.fast_marking import strip_s1_fast
    tag = "ClearNoon_r24"
    s = ROOT / "du_town13x_oneshot_20261003"
    z = np.load(s / f"s6_town13x_{tag}.npz")
    frozen = {str(k): (g, y, str(st), xo) for k, g, y, st, xo in zip(z["keys"], z["gray"], z["yellow"], z["status"], z["xobs"])}
    raw = {}
    for line in (s / f"ft_clrnet/town13x_{tag}/raw_lanes.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        raw[(r["episode_id"], r["index"])] = r["lanes"]
    labels = json.loads((ROOT / f"ch_near_wheel_pipeline_20261002/labels_test_town13x_{tag}_v6.json").read_text(encoding="utf-8"))
    checked = 0
    for e in labels["episodes"][:2]:
        tr = V.M4.S.Tracker(e["side"])
        for f in e["frames"]:
            k = (e["episode_id"], f["index"])
            if k not in raw:
                continue
            img = cv2.imread(f"E:/lane_rv2_v3/test_town13x_{tag}/{e['episode_id']}/onboard/{f['index']:03d}.png")
            if img is None:
                pytest.skip("capture images not available")
            g, y, st, xr = strip_s1_fast(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img, cv2.COLOR_BGR2HSV), raw[k], tr, f["timestamp_ns"])
            fg, fy, fst, fxo = frozen[f"{e['episode_id']}#{f['index']}"]
            assert st == fst
            assert np.array_equal(np.isnan(g), np.isnan(fg)) and np.array_equal(np.nan_to_num(g), np.nan_to_num(fg))
            assert np.array_equal(y, fy)
            checked += 1
    assert checked >= 100
