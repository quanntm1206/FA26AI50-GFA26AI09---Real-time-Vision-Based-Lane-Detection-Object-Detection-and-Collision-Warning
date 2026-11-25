"""amendment 63: miss_block (klt_lateral) and the S16 onset suppressor of scripts/phone/warn_rules_replay.py. Synthetic data only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import klt_lateral as kl  # noqa: E402
import miss_distance_eval as md  # noqa: E402
import warn_rules_replay as wr  # noqa: E402

P = wr.load_params()
CAL = {"cx": 0.0, "v0": 0.0, "H": 1.5}


# ---------------------------------------------------------------- miss_block
@pytest.mark.parametrize("x, v, ttc, hw, want", [
    (3.0, 0.0, 2.0, 1.5, True),       # far on the right, static
    (3.0, -2.0, 2.0, 1.5, False),     # xc = -1: enters the corridor
    (-3.0, 4.0, 2.0, 1.5, False),     # xc = 5: crosses
    (1.0, 0.0, 2.0, 1.5, False),      # starts inside the corridor
    (3.0, 0.0, None, 1.5, False),     # no ttc
    (3.0, None, 2.0, 1.5, False),     # no rate
    (3.0, 0.0, float("nan"), 1.5, False),
    (3.0, float("nan"), 2.0, 1.5, False),
    (3.0, float("inf"), 2.0, 1.5, False),
    (3.0, -0.3, 10.0, 1.5, True),     # ttc capped to 4: xc = 1.8 > 1.5
    (-3.0, 0.3, 10.0, 1.5, True),     # mirror image
    (3.0, -0.5, 10.0, 1.5, False),    # capped: xc = 1.0
    (3.0, 0.0, 2.0, 3.0, False),      # x not > hw
])
def test_miss_block(x, v, ttc, hw, want):
    assert kl.miss_block(x, v, ttc, hw) is want
    assert wr.miss_block_local(x, v, ttc, hw) is want


# ---------------------------------------------------------------- stage-1 helpers
def test_stage1_summarize_pass_and_choice():
    hws = md.HW_GRID
    cols = {f"blocked_{c}_{hw}": [False] * 5 for c in "AB" for hw in hws}
    df = pd.DataFrame({"group": ["invalid"] * 3 + ["valid_threat", "valid_no_threat"], **cols})
    df.loc[[0, 1], "blocked_A_1.5"] = True            # A: 2 invalid removed, no loss
    df.loc[[0, 1, 2, 3], "blocked_B_1.0"] = True      # B: 3 invalid but 1 valid threat
    res = md.summarize(df)
    assert res["candidates"]["A"]["chosen_hw"] == 1.5
    assert res["candidates"]["A"]["at_chosen"]["invalid_removed"] == 2
    assert res["candidates"]["A"]["pass"] is False    # needs >= 10 invalid removed
    assert res["candidates"]["B"]["chosen_hw"] == 1.25   # no loss at 1.25 / 1.5 / 2.0, no invalid removed: smaller hw wins
    assert res["candidates"]["B"]["per_hw"]["1.0"]["valid_threat_removed"] == 1
    assert res["B_vs_A"] is None


# ---------------------------------------------------------------- S16 replay
def track(x_m=None, u=None, *, n=40, z0=40.0, closing=10.0, cls="car", tid=1) -> pd.DataFrame:
    """Lead track closing at a constant speed. x_m: lateral position in m (scalar or per-row; u follows); u: box-centre px per row."""
    k = np.arange(n)
    z = z0 - closing * k / 10.0
    y2 = 100.0 * z0 / z
    uu = np.asarray(u, float) * np.ones(n) if u is not None else np.asarray(0.0 if x_m is None else x_m, float) * y2 / CAL["H"] * np.ones(n)
    return pd.DataFrame({"video_ms": k * 100, "track_id": tid, "cls": cls, "x1": uu, "x2": uu, "y1": 0.0, "y2": y2, "v2m_m": z,
                         "range_m": z, "is_lead": 1, "predicted": 0, "level": 0, "ttc_s": np.nan})


def run(tr, spec, calib=CAL):
    return wr.mirror(tr, P, suppress=wr.parse_suppress(spec), calib=calib)[0]


def first_on(lv) -> int:
    return int(np.argmax(np.asarray(lv) >= 1))


def test_parse_and_suffix():
    sup = wr.parse_suppress("S16:hw=1.5")
    assert sup == {"S16": {"hw": 1.5}}
    assert wr.suppress_suffix(sup) == "_S16h1.5"
    for bad in ("S16:", "S16:hw=1,x=2", "S16:a=1", "S16:hw=1;S16:hw=1"):
        with pytest.raises(ValueError):
            wr.parse_suppress(bad)


def test_far_side_track_is_blocked():
    tr = track(3.0)                                        # X = 3 m on every row
    lv0 = wr.mirror(tr, P)[0]
    assert lv0.max() >= 1                                  # present without S16
    assert run(tr, "S16:hw=1.5").max() == 0                # blocked on every row: X > hw and it never closes in
    np.testing.assert_array_equal(run(tr, "S16:hw=3.5"), lv0)   # X = 3 is not > hw
    tr_l = track(-3.0)
    assert wr.mirror(tr_l, P)[0].max() >= 1 and run(tr_l, "S16:hw=1.5").max() == 0


def test_static_u_onset_is_blocked():
    f0 = first_on(wr.mirror(track(0.0), P)[0])
    assert f0 >= 1
    y2 = float(track(0.0).y2[f0])
    tr = track(u=3.0 * y2 / CAL["H"])                      # box centre fixed in the image, X = 3 m at the onset row
    lv0 = wr.mirror(tr, P)[0]
    lv = run(tr, "S16:hw=1.5")
    assert lv0[f0] >= 1 and lv[f0] == 0
    assert (lv[:f0 + 1] == 0).all()


def test_moving_into_corridor_is_not_blocked():
    f0 = first_on(wr.mirror(track(0.0), P)[0])
    k = np.arange(40)
    tr = track(12.0 - 0.6 * k)                             # 6 m/s towards the image centre
    assert 12.0 - 0.6 * f0 > 1.5                           # the onset row is still outside the corridor
    lv0 = wr.mirror(tr, P)[0]
    assert lv0[f0] >= 1
    assert run(tr, "S16:hw=1.5")[f0] >= 1                  # enters within TTC: onset kept
    np.testing.assert_array_equal(run(tr, "S16:hw=1.5")[:f0 + 1], lv0[:f0 + 1])


def test_without_calib_raises():
    with pytest.raises(ValueError):
        run(track(3.0), "S16:hw=1.5", calib=None)
    with pytest.raises(ValueError):
        run(track(3.0), "S16:hw=1.5", calib={"cx": 0.0})


def test_centered_track_and_other_levels_unchanged():
    tr = track(0.0)
    lv0 = wr.mirror(tr, P)[0]
    np.testing.assert_array_equal(wr.mirror(tr, P, suppress=None)[0], lv0)          # no --suppress
    np.testing.assert_array_equal(run(tr, "S16:hw=1.5"), lv0)                        # inside the corridor
    both = run(tr, "S15:a=1.5,z0=15;S16:hw=1.5")
    np.testing.assert_array_equal(both, run(tr, "S15:a=1.5,z0=15"))                  # S16 adds nothing, S15 as before
    assert first_on(both) == 15
