"""amendment 75 lyne_port: behaviour on synthetic drives (Lyne README examples). No model."""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ext75"))
import lyne_port as lp  # noqa: E402

FX, W, H, CAMH = 640.0, 1280, 720, 1.5


def geom():
    return lp.Geom.from_intrinsics(FX, FX, W, H, 360.0, CAMH)


def car_box(d: float, lateral: float = 0.0, width: float = 1.8, height: float = 1.5) -> lp.Box:
    cx = W / 2 + FX * lateral / d
    bottom = H / 2 + FX * CAMH / d
    half = FX * width / d / 2
    return lp.Box((cx - half) / W, (bottom - FX * height / d) / H, (cx + half) / W, bottom / H)


def drive(gaps, v_ego, dt=0.1, cls="CAR"):
    eng = lp.LyneEngine(geom())
    levels = []
    for i, d in enumerate(gaps):
        lv, _ = eng.update([(cls, car_box(d), 0.9)], i * dt, v_ego)
        levels.append(lv)
    return levels


def test_geometry_range_recovers_distance():
    m = lp.measure("CAR", car_box(20.0), geom(), math.nan, 1.0)
    assert abs(1 / m.inv - 20.0) < 1.0


def test_relaxed_following_is_silent():
    # README: following at 20 m, headway 2.6 s at ~28 km/h -> no warning
    assert max(drive([20.0] * 60, 7.7)) == 0


def test_closing_lead_warns_before_impact():
    # 10 m/s closing from 30 m (README cut-in example reaches TTC 1.6 s at 10 m)
    gaps = [30.0 - 1.0 * i for i in range(26)]
    lv = drive(gaps, 14.0)
    first = next((i for i, x in enumerate(lv) if x >= 1), None)
    assert first is not None and gaps[first] >= 8.0            # caution well before the last 8 m
    assert max(lv) == 2


def test_alert_gate_needs_held_evidence():
    g = lp.AlertGate(0.3, 0.2)
    assert g.update(lp.CAUTION, 0.0) == lp.NONE
    assert g.update(lp.CAUTION, 0.1) == lp.NONE                # 100 ms < 300 ms
    assert g.update(lp.CAUTION, 0.3) == lp.CAUTION             # 300 ms of evidence
    assert g.update(lp.NONE, 0.4) == lp.CAUTION                # held until 600 ms... off default 0.7 s here
    assert g.update(lp.NONE, 1.2) == lp.NONE


def test_rider_merge_folds_person_into_two_wheeler():
    bike = ("MOTORCYCLE", lp.Box(0.40, 0.50, 0.50, 0.70), 0.9)
    rider = ("PEDESTRIAN", lp.Box(0.42, 0.40, 0.48, 0.60), 0.8)
    out = lp.rider_merge([bike, rider])
    assert len(out) == 1 and out[0][0] == "MOTORCYCLE" and abs(out[0][1].t - 0.40) < 1e-9
