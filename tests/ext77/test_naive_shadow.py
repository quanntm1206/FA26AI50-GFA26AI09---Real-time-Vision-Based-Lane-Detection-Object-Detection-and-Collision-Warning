"""amendment 77: shadow NAIVE mirror (scripts/ext77/naive_shadow.py) against hand cases of RangeSizePrior / RangeLeadFilter /
TtcEstimator / warningLevel and the AdasPipeline history rules (detector frames only, never cleared on a lead change)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "ext77"))
import naive_shadow as ns  # noqa: E402

PRIOR = {"car": (1.5, 0.2), "person": (1.7, 0.16), "truck": (3.0, 0.4)}
TYPES = {"tall": (1.7, 0.2), "heavy_truck": (3.4, 0.4)}
FY = ns.fy_for_width(1920)


def test_estimate_class_prior_and_alias():
    assert ns.estimate(PRIOR, "car", 500.0, 600.0, FY) == pytest.approx(FY * 1.5 / 100.0 - 1.6)
    assert ns.estimate(PRIOR, "rider", 500.0, 600.0, FY) == pytest.approx(FY * 1.7 / 100.0 - 1.6)
    assert ns.estimate(PRIOR, "boat", 500.0, 600.0, FY) is None
    assert ns.estimate(PRIOR, "car", 500.0, 501.0, FY) is None           # h <= 1 px
    assert ns.estimate(PRIOR, "car", 0.0, 1000.0, 10.0) == 0.0           # floored at 0


def test_usable_filter():
    assert ns.usable(500, 600, 1080)
    assert not ns.usable(100, 800, 1080)          # taller than 0.6 H
    assert not ns.usable(300, 400, 1080)          # bottom above 0.40 H


def test_type_blend_only_when_allowed():
    box = (800.0, 500.0, 900.0, 600.0)
    blend = ns.estimate_with_type(PRIOR, TYPES, "car", box, FY, "tall", 0.5, 1920, 1080)
    assert blend == pytest.approx(FY * (0.5 * 1.7 + 0.5 * 1.5) / 100.0 - 1.6)
    plain = FY * 1.5 / 100.0 - 1.6
    assert ns.estimate_with_type(PRIOR, TYPES, "car", box, FY, "heavy_truck", 0.9, 1920, 1080) == pytest.approx(plain)  # not for car
    assert ns.estimate_with_type(PRIOR, TYPES, "car", (0.0, 500.0, 100.0, 600.0), FY, "tall", 0.5, 1920, 1080) == pytest.approx(plain)
    assert ns.estimate_with_type(PRIOR, TYPES, "car", (800.0, 560.0, 900.0, 600.0), FY, "tall", 0.5, 1920, 1080) == pytest.approx(
        FY * 1.5 / 40.0 - 1.6)                    # h < 48 px


def test_warning_level():
    assert [ns.warning_level(x) for x in (None, float("nan"), 3.0, 2.7, 1.6, 1.5, 0.2)] == [0, 0, 0, 1, 1, 2, 2]


def _tracks(rows):
    return pd.DataFrame(rows, columns=["t_ns", "video_ms", "track_id", "cls", "x1", "y1", "x2", "y2", "is_lead", "predicted"])


def _box_for_range(r, prior_h=1.5):
    """y1, y2 of a car box whose class-prior range is r (bottom fixed at 700 px)."""
    h = FY * prior_h / (r + 1.6)
    return 700.0 - h, 700.0


def _row(t_ns, ms, tid, r, pred=0):
    y1, y2 = _box_for_range(r)
    return (t_ns, ms, tid, "car", 900.0, y1, 1000.0, y2, 1, pred)


def test_history_detector_frames_only_and_oldest_sample():
    rows = []
    for i, r in enumerate([20.0, 19.0, 18.0, 17.0, 16.0, 15.0]):        # 2 m per 100 ms = 20 m/s closing
        y1, y2 = _box_for_range(r)
        rows.append((i * 100_000_000, i * 100, 1, "car", 900.0, y1, 1000.0, y2, 1, 0))
    # a predicted row repeats an old box: no sample, but a TTC on the same history
    rows.append(_row(600_000_000, 600, 1, 30.0, 1))
    out = ns.shadow(_tracks(rows), prior=PRIOR, types={})
    assert np.isnan(out.naive_range_m.iloc[-1])
    # newest sample 15 m at 0.5 s, oldest 20 m at 0 s -> 10 m/s ... closing = 5 m / 0.5 s = 10 m/s -> TTC 1.5 s -> level 2
    assert out.naive_ttc_s.iloc[5] == pytest.approx(1.5, rel=1e-4)
    assert out.naive_level.iloc[5] == 2
    assert out.naive_ttc_s.iloc[-1] == pytest.approx(1.5, rel=1e-4)
    assert np.isnan(out.naive_ttc_s.iloc[0])                                   # < 2 samples


def test_history_not_cleared_on_lead_change():
    rows = [_row(0, 0, 1, 10.0), _row(300_000_000, 300, 2, 30.0),     # new lead, farther: range "opens" vs the old car
            _row(600_000_000, 600, 2, 29.0)]
    out = ns.shadow(_tracks(rows), prior=PRIOR, types={})
    assert np.isnan(out.naive_ttc_s.iloc[2])        # oldest sample (10 m, other car) -> opening -> no TTC, as the app with gate off
    assert out.naive_level.tolist() == [0, 0, 0]


def test_vehicle_type_from_metrics():
    y1, y2 = 600.0, 700.0
    tr = _tracks([(0, 0, 1, "car", 900.0, y1, 1000.0, y2, 1, 0)])
    met = pd.DataFrame({"t_ns": [0], "vt_label": ["tall"], "vt_conf": [1.0]})
    out = ns.shadow(tr, prior=PRIOR, types=TYPES, metrics=met)
    assert out.naive_range_m.iloc[0] == pytest.approx(FY * 1.7 / 100.0 - 1.6)
