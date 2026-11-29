"""LaneDisplayFitMirror (amendment 8 B, lane_hud_smooth=fit): shared road-model fit of the HUD lanes."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phone"))
import lane_mirror as LM  # noqa: E402

H, HZ, VX, K = 1080, 560.0, 950.0, -40.0
BS = [-180.0, 160.0, 420.0]


def lane(b, noise, rng):
    return [(VX + K / ((y - HZ) / 100) + b * ((y - HZ) / 100) + rng.uniform(-noise, noise), float(y)) for y in range(1070, 620, -17)]


def test_recovers_the_model():
    rng = random.Random(1)
    f = LM.LaneDisplayFitMirror(tau_ms=0, tol_rms=None)
    out = f.fit([lane(b, 8, rng) for b in BS], 0, H, 183, 898)
    assert abs(f.h - HZ) <= 3 and len(out) == 3
    clean = [lane(b, 0, rng) for b in BS]
    for o, c in zip(out, clean):
        for x, y in o:
            assert abs(x - LM.hud_x_at([p[1] for p in c], [p[0] for p in c], y)) < 8


def test_drops_a_jagged_lane_and_keeps_short_ones_unchanged():
    rng = random.Random(2)
    f = LM.LaneDisplayFitMirror(tau_ms=100, tol_rms=6)
    assert len(f.fit([lane(BS[0], 2, rng), lane(BS[1], 2, rng), lane(BS[2], 40, rng)], 0, H, 183, 898)) == 2
    short = [[(100.0, 900.0), (110.0, 890.0)]]
    assert LM.LaneDisplayFitMirror().fit(short, 0, H, 183, 898) == short


def test_ema_and_slot_drop():
    rng = random.Random(3)
    f = LM.LaneDisplayFitMirror(tau_ms=100, tol_rms=None)
    f.fit([lane(b, 0, rng) for b in BS], 0, H, 183, 898)
    assert len(f.slots) == 3
    f.fit([lane(BS[0], 0, rng), lane(BS[1], 0, rng)], 500, H, 183, 898)   # 500 ms later: third slot unseen > 400 ms is dropped next call
    f.fit([lane(BS[0], 0, rng), lane(BS[1], 0, rng)], 950, H, 183, 898)
    assert len(f.slots) == 2


def test_solve_linear():
    assert LM.solve_linear([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0]) == [0.8, 1.4000000000000001] or \
        all(abs(a - b) < 1e-12 for a, b in zip(LM.solve_linear([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0]), [0.8, 1.4]))
    assert LM.solve_linear([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0]) is None
