"""amendment 61: S15 (young track at far range) onset suppressor of scripts/phone/warn_rules_replay.py. Synthetic data only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import warn_rules_replay as wr  # noqa: E402

P = wr.load_params()


def track(*, n=40, z0=40.0, closing=10.0, cls="car", tid=1) -> pd.DataFrame:
    """Same synthetic track as test_warn_suppress_a59.track (lead, closing at a constant speed)."""
    k = np.arange(n)
    z = z0 - closing * k / 10.0
    return pd.DataFrame({"video_ms": k * 100, "track_id": tid, "cls": cls, "x1": 0.0, "x2": 0.0, "y1": 0.0, "y2": 100.0 * z0 / z,
                         "v2m_m": z, "range_m": z, "is_lead": 1, "predicted": 0, "level": 0, "ttc_s": np.nan})


def run(tr, spec):
    return wr.mirror(tr, P, suppress=wr.parse_suppress(spec))[0]


def first_on(lv) -> int:
    return int(np.argmax(np.asarray(lv) >= 1))


def test_parse_and_suffix():
    sup = wr.parse_suppress("S15:a=1.5,z0=15")
    assert sup == {"S15": {"a": 1.5, "z0": 15.0}}
    assert wr.suppress_suffix(sup) == "_S15a1.5z15"      # same "{key[0]}{value:g}" formatting as S12-S14
    for bad in ("S15:a=1.5", "S15:z0=15", "S15:", "S15:a=1,z0=2,x=3", "S15:a=1,z0=2;S15:a=1,z0=2"):
        with pytest.raises(ValueError):
            wr.parse_suppress(bad)


def test_young_far_onset_is_delayed_until_age():
    tr = track()                                          # range 40 - k, closing 10 m/s
    lv0 = wr.mirror(tr, P)[0]
    f0 = first_on(lv0)
    assert lv0.max() >= 1 and f0 < 15                     # without S15 the onset is younger than 1.5 s
    lv = run(tr, "S15:a=1.5,z0=15")
    assert first_on(lv) == 15 and first_on(lv) > f0       # first row with age >= 1.5 s (range 25 m > z0, but age is no longer < a)
    assert (lv[:15] == 0).all()
    np.testing.assert_array_equal(lv[15:], lv0[15:])


def test_range_not_above_z0_is_not_blocked():
    tr = track()
    lv0 = wr.mirror(tr, P)[0]
    f0 = first_on(lv0)
    z_on = float(tr.range_m[f0])
    np.testing.assert_array_equal(run(tr, f"S15:a=1.5,z0={z_on}"), lv0)    # onset range == z0 is not > z0
    np.testing.assert_array_equal(run(tr, "S15:a=1.5,z0=45"), lv0)         # above every range of the track


def test_near_range_is_not_blocked():
    tr = track(z0=8.0, closing=4.0, n=20)                 # range 8 m and below
    lv0 = wr.mirror(tr, P)[0]
    assert lv0.max() >= 1
    np.testing.assert_array_equal(run(tr, "S15:a=1.5,z0=10"), lv0)


def test_age_counts_from_first_non_lead_row():
    tr = track(n=60, z0=70.0)
    tr = tr.assign(is_lead=np.where(tr.index < 20, 0, 1))  # first seen 2 s before it becomes lead
    lv0 = wr.mirror(tr, P)[0]
    assert lv0.max() >= 1 and first_on(lv0) >= 20
    np.testing.assert_array_equal(run(tr, "S15:a=1.5,z0=15"), lv0)


def test_nan_range_does_not_block():
    tr = track()
    f0 = first_on(wr.mirror(tr, P)[0])
    nr = tr.assign(range_m=np.where(tr.index == f0, np.nan, tr.range_m))
    lv0 = wr.mirror(nr, P)[0]
    # no exception; the nan row itself is unchanged by S15 (the later far young rows are blocked as intended)
    assert run(nr, "S15:a=1.5,z0=15")[f0] == lv0[f0]
    assert run(nr, "S15:a=1.5,z0=15")[f0] == lv0[f0]


@pytest.mark.parametrize("spec", [None, "S12:m=2", "S13:k=1,w=1.0,rmax=1000", "S14:a=0.3"])
def test_without_s15_levels_are_unchanged(spec):
    tr = track().assign(ego_speed_mps=8.0, ego_along_mps2=0.0)
    base = wr.mirror(tr, P)[0]
    if spec is None:
        np.testing.assert_array_equal(wr.mirror(tr, P, suppress=None)[0], base)
    elif spec.startswith("S12"):
        cal = {"cx": 0.0, "v0": 0.0, "H": 1.5}
        lv = wr.mirror(tr, P, suppress=wr.parse_suppress(spec), calib=cal, road=pd.DataFrame({"video_ms": tr.video_ms, "divided": 0}))[0]
        np.testing.assert_array_equal(lv, base)
    else:
        np.testing.assert_array_equal(run(tr, spec), base)
