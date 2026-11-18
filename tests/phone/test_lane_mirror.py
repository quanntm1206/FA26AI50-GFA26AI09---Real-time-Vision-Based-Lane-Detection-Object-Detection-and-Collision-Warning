"""Tests of scripts/phone/lane_mirror.py (Python mirrors of UfldV2Decoder, LaneCleaner.cleanImage, LaneSmoother, LaneInterpolator):
the shared Kotlin fixture file is reproduced, plus edge cases. numpy only, synthetic data."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import lane_mirror as lm  # noqa: E402

FIXTURES = ROOT / "apps" / "android" / "app" / "src" / "test" / "resources" / "lane_mirror_fixtures_v1.json"
FX = json.loads(FIXTURES.read_text(encoding="utf-8"))
TOL = 1e-3   # the mirror reproduces the hand-derived numbers far below the 0.5 px Kotlin tolerance

ALL_CASES = ([("decoder", c["name"]) for c in FX["decoder"]] + [("smoother", c["name"]) for c in FX["smoother"]]
             + [("interpolator", c["name"]) for c in FX["interpolator"]])


def test_fixture_file_shape():
    assert FX["version"] == 1 and FX["tolerance_px"] == 0.5
    assert len(ALL_CASES) >= 12
    assert len(FX["decoder"]) >= 5 and len(FX["smoother"]) >= 8 and len(FX["interpolator"]) >= 5
    assert len({n for _, n in ALL_CASES}) == len(ALL_CASES)   # unique names


@pytest.mark.parametrize("kind,name", ALL_CASES)
def test_mirror_reproduces_fixture(kind, name):
    rows = {(r["kind"], r["case"]): r["error"] for r in lm.run_fixtures(FX, TOL)}
    assert rows[(kind, name)] is None, rows[(kind, name)]


def test_fixtures_cover_the_registered_smoother_behaviours():
    names = " ".join(c["name"] for c in FX["smoother"])
    for needle in ("match", "hold", "expiry", "grows", "shrinks", "70_px", "v1"):
        assert needle in names, needle


def test_fixture_cli_exit_code_and_summary(capsys):
    assert lm.main(["--fixtures", str(FIXTURES)]) == 0
    s = json.loads(capsys.readouterr().out)
    assert s["failures"] == 0 and s["cases"] == len(ALL_CASES)


# ---- decoder


def _case(name):
    return next(c for c in FX["decoder"] if c["name"] == name)


def test_row_anchors_match_clrnet_priors():
    assert lm.row_y(0, 72) == pytest.approx(590.0)
    assert lm.row_y(71, 72) == pytest.approx(270.0)
    assert lm.row_y(1, 5) == pytest.approx(510.0)


def test_decoder_accepts_flat_split_and_single_unnamed_output():
    c = _case("d1_two_lanes_second_dropped")
    flat = lm.logits_from_sparse(c)
    kw = dict(grid=c["grid"], lanes=c["lanes"], rows=c["rows"], min_points=c["min_points"])
    ref = lm.decode_ufldv2({"logits": flat}, **kw)
    n = c["lanes"] * c["rows"] * c["grid"]
    split = {"loc": flat[:n].reshape(c["lanes"], c["rows"], c["grid"]), "exist": flat[n:].reshape(c["lanes"], c["rows"], 2)}
    assert lm.decode_ufldv2(split, **kw) == ref
    assert lm.decode_ufldv2({"output": flat.reshape(1, -1)}, **kw) == ref
    assert len(ref) == 1 and len(ref[0]) == 4


def test_decoder_rejects_wrong_size_and_ambiguous_outputs():
    with pytest.raises(ValueError):
        lm.decode_ufldv2({"logits": np.zeros(10, dtype=np.float32)}, grid=41, lanes=2, rows=5)
    with pytest.raises(ValueError):
        lm.decode_ufldv2({"a": np.zeros(3), "b": np.zeros(3)}, grid=41, lanes=2, rows=5)


def test_decoder_default_size_like_kotlin_unit_test():
    lanes, rows, grid = 4, 72, 100
    loc = np.zeros((lanes, rows, grid), dtype=np.float32)
    ex = np.zeros((lanes, rows, 2), dtype=np.float32)
    ex[..., 0], ex[..., 1] = 5.0, -5.0
    for r in range(10):
        loc[1, r, 50] = 10.0
        ex[1, r] = (-5.0, 5.0)
    loc[2, 0, 10] = 10.0
    ex[2, 0] = (-5.0, 5.0)          # single point -> dropped
    out = lm.decode_ufldv2({"logits": np.concatenate([loc.reshape(-1), ex.reshape(-1)])}, grid=grid)
    assert len(out) == 1 and len(out[0]) == 10
    assert out[0][0][0] == pytest.approx(50 * 1639.0 / 99, abs=1e-3)
    assert all(q[1] < p[1] for p, q in zip(out[0], out[0][1:]))     # bottom -> top


# ---- rounding, smoother, interpolator


def test_round_is_half_up_like_kotlin():
    assert [lm._rnd(v) for v in (0.5, 1.5, 2.5, -0.5, -1.5, 599.4)] == [1, 2, 3, 0, -1, 599]


def test_mean_dx_needs_two_shared_rows_and_rounds_y():
    a = [(0.0, 600.0)]
    assert lm.mean_dx(a, [(0.0, 600.0), (0.0, 590.0)]) is None
    p = [(100.0, 600.2), (110.0, 590.4)]
    q = [(130.0, 599.8), (150.0, 590.1)]     # same rounded rows 600 / 590
    assert lm.mean_dx(p, q) == pytest.approx(35.0)     # (|100 - 130| + |110 - 150|) / 2


def test_smoother_v1_v2_factories_and_reset():
    assert (lm.LaneSmootherMirror.v1().hold_ms, lm.LaneSmootherMirror.v1().grow_rate) == (0, 1.0)
    assert (lm.LaneSmootherMirror.v2().hold_ms, lm.LaneSmootherMirror.v2().grow_rate) == (400, 0.3)
    s = lm.LaneSmootherMirror.v2()
    lane = [(100.0, 600.0), (100.0, 590.0)]
    s.smooth([lane], 0)
    s.reset()
    assert s.smooth([], 100) == []                       # nothing held after reset
    far = [(140.0, 600.0), (140.0, 590.0)]
    assert s.smooth([far], 200) == [far]                 # no history: passes through


def test_smoother_never_adds_rows_the_model_did_not_output():
    s = lm.LaneSmootherMirror.v2()
    ys = [600.0 - 10 * i for i in range(6)]
    s.smooth([[(100.0, y) for y in ys]], 0)
    new = [(110.0, y) for y in (600.0, 590.0, 580.0, 570.0, 560.0, 550.0, 540.0, 530.0)]
    out = s.smooth([new], 100)
    assert {y for _, y in out[0]} <= {y for _, y in new}


def test_interpolator_reset_and_first_push_unmatched():
    ip = lm.LaneInterpolatorMirror()
    lane = [(100.0, 600.0), (100.0, 590.0), (100.0, 580.0)]
    ip.push([lane], 1000)
    assert ip.at(1500) == [lane]
    ip.reset()
    assert ip.at(1500) == []


# ---- cleaner wrapper and bitmap mapping


def test_map_to_bitmap_scales_and_offsets():
    out = lm.map_to_bitmap([[(0.0, 590.0), (1640.0, 270.0)]], 0.0, 183.0, 1920.0, 690.0)
    assert out[0][0] == pytest.approx((0.0, 183.0 + 690.0))
    assert out[0][1] == pytest.approx((1920.0, 183.0 + 690.0 * 270.0 / 590.0), abs=1e-2)


def test_clean_image_keeps_a_straight_lane():
    sx, sy, x0, y0 = 1920 / 1640.0, 690 / 590.0, 0.0, 183.0
    ys = np.linspace(590.0, 270.0, 30)
    cu = [(800.0 + 0.3 * (y - 430.0), y) for y in ys]
    lane = [(x * sx + x0, y * sy + y0) for x, y in cu]
    out = lm.clean_image([lane], sx, sy, x0, y0)
    assert len(out) == 1 and len(out[0]) == len(lane)
    for (ox, oy), (ix, iy) in zip(out[0], lane):
        assert ox == pytest.approx(ix, abs=0.05) and oy == pytest.approx(iy, abs=0.05)


def test_clean_image_drops_a_lane_with_a_single_point_and_keeps_two():
    assert lm.clean_image([[(100.0, 600.0)]], 1.0, 1.0) == []
    two = [(100.0, 600.0), (110.0, 500.0)]
    assert lm.clean_image([two], 1.0, 1.0) == [two]
