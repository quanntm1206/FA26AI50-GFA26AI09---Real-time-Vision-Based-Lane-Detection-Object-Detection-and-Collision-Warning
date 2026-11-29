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
             + [("interpolator", c["name"]) for c in FX["interpolator"]]
             + [("curve", c["name"]) for c in FX["curve"]] + [("smoother_v3", c["name"]) for c in FX["smoother_v3"]]
             + [("row_filter", c["name"]) for c in FX["row_filter"]] + [("occlusion", c["name"]) for c in FX["occlusion"]]
             + [("hud_smoother", c["name"]) for c in FX["hud_smoother"]]
             + [("vp", c["name"]) for c in FX["vp"]] + [("virtual_lane", c["name"]) for c in FX["virtual_lane"]]
             + [("plausibility", c["name"]) for c in FX["plausibility"]])


def test_fixture_file_shape():
    assert FX["version"] == 1 and FX["tolerance_px"] == 0.5
    assert len(ALL_CASES) >= 12
    assert len(FX["decoder"]) >= 5 and len(FX["smoother"]) >= 8 and len(FX["interpolator"]) >= 5
    assert len(FX["curve"]) >= 3 and len(FX["smoother_v3"]) >= 8      # amendment 4
    assert len(FX["row_filter"]) + len(FX["occlusion"]) >= 8 and len(FX["row_filter"]) >= 5 and len(FX["occlusion"]) >= 6   # amendment 4b
    assert {c.get("window", 1) for c in FX["decoder"]} == {1, 2, 3}     # amendment 5: SD windows
    assert len(FX["hud_smoother"]) >= 6                                   # amendment 5: HS
    assert len(FX["vp"]) + len(FX["virtual_lane"]) + len(FX["plausibility"]) >= 10     # amendment 6: VP
    assert len(FX["vp"]) >= 5 and len(FX["virtual_lane"]) >= 3 and len(FX["plausibility"]) >= 10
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




# ---- amendment 4: LaneCurveMirror, clean_image_curves, LaneSmootherV3Mirror

import lane_clean  # noqa: E402  (LaneCleaner.kt mirror)

CTX = (1000.0, 0.0, 100.0)    # image_w, crop_top, crop_h -> centre 500, y_ref = 85


def _vl(x, y_min=60.0, y_max=100.0):
    return lm.LaneCurveMirror(x, 0.0, 0.0, y_min, y_max)


def test_v3_fixtures_cover_the_registered_rules():
    names = " ".join(c["name"] for c in FX["smoother_v3"])
    for needle in ("slots", "gating", "switch", "shrink", "growth", "hold", "duplicate"):
        assert needle in names, needle


def test_curve_x_of_known_quadratic_and_sample_order():
    c = lm.LaneCurveMirror(300.0, 20.0, 5.0, 60.0, 100.0)
    assert c.x(430.0) == pytest.approx(300.0)
    assert c.x(100.0) == pytest.approx(288.45)
    s = c.sample()
    assert [y for _, y in s] == [100.0, 90.0, 80.0, 70.0, 60.0]                      # from y_max up to y_min, 10 px apart
    assert [x for x, _ in s] == pytest.approx([288.45, 289.8, 291.25, 292.8, 294.45], abs=1e-4)


def test_curve_sample_last_point_degenerate_ranges_and_bad_step():
    assert [y for _, y in lm.LaneCurveMirror(0.0, 0.0, 0.0, 74.0, 100.0).sample()] == [100.0, 90.0, 80.0, 74.0]
    assert [y for _, y in lm.LaneCurveMirror(0.0, 0.0, 0.0, 60.0, 100.0).sample(25.0)] == [100.0, 75.0, 60.0]
    assert lm.LaneCurveMirror(100.0, 0.0, 0.0, 85.0, 85.0).sample() == [(100.0, 85.0)]
    assert lm.LaneCurveMirror(100.0, 0.0, 0.0, 90.0, 85.0).sample() == []
    with pytest.raises(ValueError):
        lm.LaneCurveMirror(100.0, 0.0, 0.0, 60.0, 100.0).sample(0.0)


def test_curve_to_image_equals_mapping_the_points():
    cu = lm.LaneCurveMirror(800.0, 50.0, -7.0, 280.0, 590.0)
    sx, sy, x0, y0 = 1920 / 1640.0, 690 / 590.0, 12.0, 183.0
    img = cu.to_image(sx, sy, x0, y0)
    assert img.y_min == pytest.approx(280.0 * sy + y0) and img.y_max == pytest.approx(590.0 * sy + y0)
    for y in (280.0, 333.3, 430.0, 512.5, 590.0):
        assert img.x(y * sy + y0) == pytest.approx(cu.x(y) * sx + x0, abs=1e-6)
    with pytest.raises(ValueError):
        cu.to_image(0.0, 1.0)


def test_from_points_recovers_the_cleaner_quadratic():
    pts = [(700.0 + 0.004 * (590.0 - y) ** 2 + 0.5 * (590.0 - y), y) for y in (590.0 - 4.5 * i for i in range(60))]
    r = lane_clean.fit_lane(pts)
    assert len(r) == 60
    c = lm.LaneCurveMirror.from_points(r)
    assert (c.c0, c.c1, c.c2) == pytest.approx((882.4, -178.0, 40.0), abs=1e-6)      # in t = (y - 430) / 100
    assert c.y_max == 590.0 and c.y_min == pytest.approx(590.0 - 4.5 * 59)
    with pytest.raises(ValueError):
        lm.LaneCurveMirror.from_points([(1.0, 2.0)])


def test_clean_image_curves_follow_the_clean_image_points():
    sx, sy, x0, y0 = 1920 / 1640.0, 690 / 590.0, 0.0, 183.0
    ys = np.linspace(590.0, 270.0, 30)
    lane = [((800.0 + 0.3 * (y - 430.0)) * sx + x0, y * sy + y0) for y in ys]
    pts = lm.clean_image([lane], sx, sy, x0, y0)
    cur = lm.clean_image_curves([lane], sx, sy, x0, y0)
    assert len(pts) == len(cur) == 1
    for x, y in pts[0]:
        assert cur[0].x(y) == pytest.approx(x, abs=0.05)
    assert cur[0].y_max == pytest.approx(max(y for _, y in pts[0]), abs=0.01)
    assert cur[0].y_min == pytest.approx(min(y for _, y in pts[0]), abs=0.01)


def test_clean_image_curves_drop_single_point_lanes_and_keep_a_two_point_line():
    assert lm.clean_image_curves([[(100.0, 600.0)]], 1.0, 1.0) == []
    c = lm.clean_image_curves([[(100.0, 600.0), (110.0, 500.0)]], 1.0, 1.0)
    assert len(c) == 1 and c[0].x(600.0) == pytest.approx(100.0, abs=1e-3) and c[0].x(500.0) == pytest.approx(110.0, abs=1e-3)
    assert (c[0].y_min, c[0].y_max) == (500.0, 600.0)


def test_v3_noise_constants_and_covariance_of_the_filter():
    assert lm.PROCESS_NOISE == (4.0, 2.0, 1.0) and lm.MEASUREMENT_NOISE == (25.0, 16.0, 9.0)
    s = lm.LaneSmootherV3Mirror()
    s.smooth_curves([_vl(300.0)], 0, *CTX)
    assert s._slots[lm.EGO_L].p == [25.0, 16.0, 9.0]                                  # a new track starts with P = R
    s.smooth_curves([_vl(300.0)], 100, *CTX)
    p = s._slots[lm.EGO_L].p
    assert p[0] == pytest.approx(29.0 * 25.0 / 54.0) and p[1] == pytest.approx(18.0 * 16.0 / 34.0) and p[2] == pytest.approx(10.0 * 9.0 / 19.0)


def test_v3_defaults_reset_and_slot_order():
    s = lm.LaneSmootherV3Mirror()
    assert (s.hold_ms, s.grow_rate, s.shrink_rate, s.gate_px, s.y_ref_frac) == (400, 0.3, 0.3, 60.0, 0.85)
    out = s.smooth([_vl(900.0), _vl(100.0), _vl(300.0), _vl(50.0), _vl(700.0)], 0, *CTX)
    assert [ln[0][0] for ln in out] == pytest.approx([300.0, 700.0, 100.0, 900.0], abs=1e-3)   # ego-L, ego-R, adj-L, adj-R
    assert all(ln[0][1] > ln[-1][1] for ln in out)
    s.reset()
    assert s.smooth([], 100, *CTX) == []


def test_v3_gate_and_hold_boundaries():
    s = lm.LaneSmootherV3Mirror()
    s.smooth([_vl(300.0)], 0, *CTX)
    assert s.smooth_curves([_vl(360.0)], 100, *CTX)[0].c0 > 300.0         # exactly 60 px is inside the gate
    s2 = lm.LaneSmootherV3Mirror()
    s2.smooth([_vl(300.0)], 0, *CTX)
    assert s2.smooth_curves([_vl(360.5)], 100, *CTX)[0].c0 == 300.0       # 60.5 px: gated out, slot held unchanged
    assert len(s2.smooth_curves([], 400, *CTX)) == 1 and s2.smooth_curves([], 401, *CTX) == []


def test_v3_random_results_never_give_more_than_four_lanes():
    rng = np.random.default_rng(7)
    s = lm.LaneSmootherV3Mirror()
    for k in range(300):
        xs = rng.uniform(0.0, 1000.0, size=int(rng.integers(0, 7)))
        out = s.smooth_curves([_vl(float(x)) for x in xs], 100 * k, *CTX)
        assert len(out) <= 4


# ---- amendment 4b: C1 row-continuity filter and O1 occlusion


def test_row_filter_and_occlusion_fixtures_cover_the_registered_rules():
    rf = " ".join(c["name"] for c in FX["row_filter"])
    for needle in ("bar", "three_consecutive", "dy", "inclusive", "resets"):
        assert needle in rf, needle
    oc = " ".join(c["name"] for c in FX["occlusion"])
    for needle in ("inside", "truncat", "half", "class", "conf", "side"):
        assert needle in oc, needle


def _box(x1, y1, x2, y2, conf=0.9, cls="car"):
    return (x1, y1, x2, y2, conf, cls)


def test_row_filter_constants_and_first_point_kept():
    assert (lm.ROWFILTER_MIN_CELLS, lm.ROWFILTER_SLOPE, lm.ROWFILTER_MAX_DROPS, lm.ROWFILTER_GRID) == (2.0, 0.15, 3, 100)
    assert lm.lane_row_filter([[(500.0, 100.0)]], 10.0) == [[(500.0, 100.0)]]        # one point passes (the cleaner drops it)
    assert lm.lane_row_filter([[]], 10.0) == [] and lm.lane_row_filter([], 10.0) == []


def test_row_filter_compares_with_the_previous_kept_point_not_the_previous_point():
    # 150 is dropped; 104 is compared with 102 (kept), not with 150
    out = lm.lane_row_filter([[(100.0, 500.0), (102.0, 490.0), (150.0, 480.0), (104.0, 470.0)]], 10.0)
    assert out == [[(100.0, 500.0), (102.0, 490.0), (104.0, 470.0)]]


def test_row_filter_limit_scales_with_cell_size_and_dy():
    ln = [(100.0, 500.0), (105.0, 490.0)]
    assert lm.lane_row_filter([ln], 1.0) == [[(100.0, 500.0)]]          # limit max(2, 1.5) = 2 < 5
    assert lm.lane_row_filter([ln], 10.0) == [ln]                        # limit 20
    far = [(100.0, 600.0), (135.0, 300.0)]
    assert lm.lane_row_filter([far], 10.0) == [far]                      # 0.15 * 300 = 45 >= 35
    assert lm.lane_row_filter([[(100.0, 600.0), (146.0, 300.0)]], 10.0) == [[(100.0, 600.0)]]   # 46 > 45


def test_row_filter_rejects_a_bad_cell_size():
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            lm.lane_row_filter([], bad)


def test_row_filter_is_idempotent_on_its_own_output():
    rng = np.random.default_rng(3)
    lane = [(float(500 + rng.normal(0, 30)), 590.0 - 8.0 * i) for i in range(72)]
    once = lm.lane_row_filter([lane], 16.4)
    assert lm.lane_row_filter(once, 16.4) == once


def test_occlusion_keeps_only_vehicle_boxes_with_enough_confidence():
    boxes = [_box(0, 0, 1, 1, cls="car"), _box(0, 0, 1, 1, cls="truck"), _box(0, 0, 1, 1, cls="bus"), _box(0, 0, 1, 1, cls="motorcycle"),
             _box(0, 0, 1, 1, cls="person"), _box(0, 0, 1, 1, cls="bicycle"), _box(0, 0, 1, 1, conf=0.29), _box(0, 0, 1, 1, conf=0.3)]
    assert len(lm.occlusion_vehicle_boxes(boxes)) == 5
    assert (lm.OCC_VEHICLE_CLASSES, lm.OCC_MIN_CONF, lm.OCC_DROP_SHARE) == (("car", "truck", "bus", "motorcycle"), 0.3, 0.5)


def test_occlusion_without_vehicle_boxes_returns_the_input_object():
    lanes = [[(100.0, 500.0), (100.0, 480.0)]]
    assert lm.lane_occlusion(lanes, []) is lanes
    assert lm.lane_occlusion(lanes, [_box(90, 400, 110, 600, cls="person")]) is lanes


def test_occlusion_half_inside_is_dropped_but_just_under_half_is_cut():
    four = [(100.0, 500.0), (100.0, 480.0), (100.0, 460.0), (100.0, 440.0)]
    assert lm.lane_occlusion([four], [_box(90, 430, 110, 470)]) == []                                  # 2 / 4
    assert lm.lane_occlusion([four], [_box(90, 450, 110, 470)]) == [[(100.0, 500.0), (100.0, 480.0)]]  # 1 / 4: cut at 470, 480 stays
    assert lm.lane_occlusion([four], [_box(90, 430, 110, 445)]) == [[(100.0, 500.0), (100.0, 480.0), (100.0, 460.0)]]


def test_occlusion_lowest_bottom_edge_of_the_first_inside_point_wins():
    ln = [(60.0, 520.0), (70.0, 505.0), (80.0, 495.0), (90.0, 480.0), (100.0, 460.0), (110.0, 440.0), (120.0, 420.0), (130.0, 400.0), (140.0, 380.0)]
    out = lm.lane_occlusion([ln], [_box(90, 440, 110, 490), _box(90, 430, 110, 500)])
    assert out == [[(60.0, 520.0), (70.0, 505.0)]]          # cut at 500, not 490: (80, 495) beside the boxes goes too


def test_occlusion_lane_cut_down_to_nothing_is_dropped_and_other_lanes_survive():
    lanes = [[(100.0, 480.0), (100.0, 460.0), (100.0, 300.0), (100.0, 280.0), (100.0, 260.0)], [(700.0, 500.0), (700.0, 480.0)]]
    out = lm.lane_occlusion(lanes, [_box(90, 470, 110, 490)])      # 480 inside is the first point: nothing before it
    assert out == [[(700.0, 500.0), (700.0, 480.0)]]


def test_occlusion_accepts_numpy_points_and_returns_float_tuples():
    out = lm.lane_occlusion([np.array([[100.0, 500.0], [100.0, 440.0], [100.0, 430.0], [100.0, 300.0]])], [_box(90, 435, 110, 445)])
    assert out == [[(100.0, 500.0)]]


# ---- amendment 5: decoder window (SD)


def test_decoder_window_default_is_one_and_the_wider_means_follow_the_hand_values():
    c = _case("d8_window_2_asymmetric_row")
    kw = dict(grid=c["grid"], lanes=c["lanes"], rows=c["rows"], min_points=c["min_points"])
    out = {"logits": lm.logits_from_sparse(c)}
    step = 1639.0 / 40
    w1 = lm.decode_ufldv2(out, **kw)
    assert w1 == lm.decode_ufldv2(out, window=1, **kw)
    assert w1[0][0][0] / step == pytest.approx(36.5 / (11 / 6), abs=1e-4)                  # cells 19 .5, 20 1, 21 1/3
    assert lm.decode_ufldv2(out, window=2, **kw)[0][0][0] / step == pytest.approx(12960 / 655, abs=1e-4)
    assert lm.decode_ufldv2(out, window=3, **kw)[0][0][0] / step == pytest.approx(3171 / 164, abs=1e-4)
    with pytest.raises(ValueError):
        lm.decode_ufldv2(out, window=0, **kw)


def test_decoder_window_wider_than_the_grid_is_the_whole_row():
    c = _case("d11_window_2_clamped_at_left_edge")
    kw = dict(grid=c["grid"], lanes=c["lanes"], rows=c["rows"], min_points=c["min_points"])
    out = {"logits": lm.logits_from_sparse(c)}
    whole = lm.decode_ufldv2(out, window=500, **kw)
    assert len(whole[0]) == 2
    assert whole[0][0][0] == pytest.approx(lm.decode_ufldv2(out, window=3, **kw)[0][0][0], abs=1e-6)   # the other cells weigh ~1e-13


def test_decoder_window_does_not_move_a_sharp_peak():
    c = _case("d1_two_lanes_second_dropped")
    kw = dict(grid=c["grid"], lanes=c["lanes"], rows=c["rows"], min_points=c["min_points"])
    out = {"logits": lm.logits_from_sparse(c)}
    ref = lm.decode_ufldv2(out, **kw)
    for w in (2, 3):
        got = lm.decode_ufldv2(out, window=w, **kw)
        assert [p[1] for p in got[0]] == [p[1] for p in ref[0]]
        assert [p[0] for p in got[0]] == pytest.approx([p[0] for p in ref[0]], abs=1e-6)


# ---- amendment 5: LaneHudSmoother (HS)

import math  # noqa: E402

HUD_CTX = (1000.0, 300.0, 300.0)      # image_w, crop_top, crop_h: y_ref = 300 + 0.85 * 300 = 555


def _hl(x, y_max=600, y_min=500, step=20):
    """Vertical lane of 6 points (x, 600) ... (x, 500), near -> far."""
    return [(float(x), float(y)) for y in range(y_max, y_min - 1, -step)]


def _hx(lane):
    return [p[0] for p in lane]


def _one_euro_ref(xs, dts, min_cutoff=0.5, beta=0.02, d_cutoff=1.0):
    """Reference 1 Euro filter written out from the formulas (first sample passes, speed from the raw signal)."""
    x_hat, dx_hat, prev = xs[0], 0.0, xs[0]
    out = [x_hat]
    for x, dt in zip(xs[1:], dts):
        a_d = 1.0 / (1.0 + (1.0 / (2.0 * math.pi * d_cutoff)) / dt)
        dx_hat += a_d * ((x - prev) / dt - dx_hat)
        cutoff = min_cutoff + beta * abs(dx_hat)
        x_hat += (1.0 / (1.0 + (1.0 / (2.0 * math.pi * cutoff)) / dt)) * (x - x_hat)
        prev = x
        out.append(x_hat)
    return out


def test_hud_constants_are_the_registered_ones():
    assert (lm.HUD_MIN_CUTOFF_HZ, lm.HUD_BETA, lm.HUD_D_CUTOFF_HZ) == (0.5, 0.02, 1.0)
    assert (lm.HUD_RESET_PX, lm.HUD_DROP_MS, lm.HUD_LEVELS, lm.HUD_Y_REF_FRAC) == (120.0, 400, 8, 0.85)


def test_hud_fixtures_cover_the_registered_behaviours():
    names = " ".join(c["name"] for c in FX["hud_smoother"])
    for needle in ("constant", "step", "reset", "held", "dropped", "slot_order"):
        assert needle in names, needle


def test_hud_constant_lane_stays_and_is_sampled_at_eight_levels():
    sm = lm.LaneHudSmootherMirror()
    for k in range(6):
        out = sm.smooth([_hl(300)], 33 * k, *HUD_CTX)
        assert len(out) == 1 and len(out[0]) == 8
        assert _hx(out[0]) == pytest.approx([300.0] * 8, abs=1e-6)
        assert out[0][0][1] == 600.0 and out[0][-1][1] == pytest.approx(500.0)
        assert all(q[1] < p[1] for p, q in zip(out[0], out[0][1:]))           # near -> far


def test_hud_step_follows_the_one_euro_formula_and_the_fixture_numbers():
    sm = lm.LaneHudSmootherMirror()
    xs = [300.0, 350.0, 350.0, 350.0, 380.0, 380.0]
    ts = [0, 33, 66, 100, 133, 150]
    ref = _one_euro_ref(xs, [(b - a) / 1000.0 for a, b in zip(ts, ts[1:])])
    got = [sm.smooth([_hl(x)], t, *HUD_CTX)[0][0][0] for x, t in zip(xs, ts)]
    assert got == pytest.approx(ref, abs=1e-6)
    assert got[1] == pytest.approx(327.0928, abs=1e-3) and got[2] == pytest.approx(338.5316, abs=1e-3)


def test_hud_step_converges_without_overshoot():
    sm = lm.LaneHudSmootherMirror()
    for k in range(3):
        sm.smooth([_hl(300)], 33 * k, *HUD_CTX)
    prev_err = None
    for k in range(3, 63):
        x = sm.smooth([_hl(350)], 33 * k, *HUD_CTX)[0][0][0]
        err = 350.0 - x
        assert err >= -1e-9
        assert prev_err is None or err <= prev_err + 1e-9
        prev_err = err
    assert prev_err < 0.5


@pytest.mark.parametrize("jump,reset", [(119.0, False), (121.0, True), (150.0, True), (-121.0, True)])
def test_hud_reset_needs_more_than_120_px(jump, reset):
    sm = lm.LaneHudSmootherMirror()
    for k in range(3):
        sm.smooth([_hl(300)], 33 * k, *HUD_CTX)
    x = sm.smooth([_hl(300 + jump)], 99, *HUD_CTX)[0][0][0]
    if reset:
        assert x == pytest.approx(300.0 + jump, abs=1e-6)        # drawn where the lane is: no slow slide
    else:
        assert abs(x - (300.0 + jump)) > 10.0                    # smoothed


def test_hud_reset_restarts_the_filter_state():
    sm = lm.LaneHudSmootherMirror()
    for k in range(3):
        sm.smooth([_hl(300)], 33 * k, *HUD_CTX)
    sm.smooth([_hl(450)], 99, *HUD_CTX)
    x = sm.smooth([_hl(460)], 132, *HUD_CTX)[0][0][0]
    assert 450.0 < x < 460.0


def test_hud_absent_slot_is_held_to_400_ms_after_its_last_lane_then_dropped():
    sm = lm.LaneHudSmootherMirror()
    first = sm.smooth([_hl(300)], 0, *HUD_CTX)
    assert sm.smooth([], 100, *HUD_CTX) == first
    assert sm.smooth([], 400, *HUD_CTX) == first             # 400 ms after the last lane: still drawn
    assert sm.smooth([], 401, *HUD_CTX) == []                # > 400 ms: dropped
    back = sm.smooth([_hl(320)], 500, *HUD_CTX)
    assert _hx(back[0]) == pytest.approx([320.0] * 8, abs=1e-6)
    sm.reset()
    sm.smooth([_hl(300)], 0, *HUD_CTX)
    sm.smooth([], 300, *HUD_CTX)
    assert sm.smooth([], 401, *HUD_CTX) == []                # the absence at 300 ms did not extend the hold


def test_hud_slot_order_surplus_and_uncovered_lanes():
    sm = lm.LaneHudSmootherMirror()
    out = sm.smooth([_hl(900), _hl(50), _hl(700), _hl(100), _hl(300)], 0, *HUD_CTX)
    assert [round(ln[0][0]) for ln in out] == [300, 700, 100, 900]       # ego-L, ego-R, adj-L, adj-R; the third left lane is ignored
    sm.reset()
    assert sm.smooth([_hl(300, y_max=540, y_min=480), [(700.0, 560.0)]], 0, *HUD_CTX) == []   # y_ref 555 not covered / one point


def test_hud_same_frame_time_keeps_the_last_drawn_lane():
    sm = lm.LaneHudSmootherMirror()
    a = sm.smooth([_hl(300)], 100, *HUD_CTX)
    assert sm.smooth([_hl(310)], 100, *HUD_CTX) == a


def test_hud_levels_span_the_lane_and_fit_a_slanted_line():
    line = [(200.0 + 0.5 * (600 - y), float(y)) for y in range(600, 399, -20)]
    out = lm.LaneHudSmootherMirror().smooth([line], 0, *HUD_CTX)[0]
    assert out[0][1] == 600.0 and out[-1][1] == pytest.approx(400.0)
    for x, y in out:
        assert x == pytest.approx(200.0 + 0.5 * (600 - y), abs=1e-6)


def test_hud_fit_curve_and_x_at():
    c = lm.hud_fit_curve(_hl(300))
    assert (c.c0, c.c1, c.c2) == pytest.approx((300.0, 0.0, 0.0), abs=1e-6)
    assert (c.y_min, c.y_max) == (500.0, 600.0)
    assert lm.hud_fit_curve([(1.0, 2.0)]) is None
    ys, xs = [600.0, 500.0, 400.0], [10.0, 20.0, 40.0]
    assert lm.hud_x_at(ys, xs, 700.0) == 10.0 and lm.hud_x_at(ys, xs, 300.0) == 40.0
    assert lm.hud_x_at(ys, xs, 550.0) == pytest.approx(15.0)
    assert lm.hud_x_at(ys, xs, 450.0) == pytest.approx(30.0)


def test_hud_match_index_finds_the_smoothed_lane():
    drawn = lm.LaneHudSmootherMirror().smooth([_hl(300), _hl(700)], 0, *HUD_CTX)
    assert lm.hud_match_index(_hl(712), drawn) == 1
    assert lm.hud_match_index(_hl(290), drawn) == 0
    assert lm.hud_match_index(_hl(500), drawn) is None                    # 200 px from both
    assert lm.hud_match_index(_hl(300, y_max=400, y_min=300), drawn) is None   # no point inside the drawn y range
    assert lm.hud_match_index(_hl(300), []) is None


# ---- amendment 6: VanishingPointMirror, VirtualLaneMirror, LanePlausibilityMirror

VP_ROWS = [600, 560, 520, 480, 440, 400, 360, 320]       # 1000 x 600 image, lower 40 % = the first three rows
PL_ROWS = [570, 540, 510, 480, 450, 420, 390, 360]


def _through(vx, vy, s, rows=VP_ROWS, dx=0.0):
    """Lane x = vx + dx + s * (y - vy) at every row: a straight lane through the vanishing point (vx, vy)."""
    return [(vx + dx + s * (y - vy), float(y)) for y in rows]


def _vp_est(**kw):
    return lm.VanishingPointMirror(1000, 600, **kw)


def _feed(est, vx, vy, n=1):
    for _ in range(n):
        assert est.update(_through(vx, vy, -1.0), _through(vx, vy, 0.75))


def test_vp_constants_and_fallback_until_five_results():
    assert (lm.VP_MIN_ACCEPTED, lm.VP_WINDOW, lm.VP_FALLBACK_HORIZON_FRAC) == (5, 60, 0.45)
    assert (lm.VP_LOWER_SHARE, lm.VP_MIN_POINTS, lm.VP_Y_MIN_FRAC, lm.VP_Y_MAX_FRAC) == (0.4, 3, 0.30, 0.60)
    est = _vp_est()
    assert est.vp() == pytest.approx((500.0, 270.0)) and est.mad() is None and not est.is_established()
    _feed(est, 520, 240, 4)
    assert est.count() == 4 and est.vp() == pytest.approx((500.0, 270.0))
    _feed(est, 520, 240)
    assert est.is_established() and est.vp() == pytest.approx((520.0, 240.0)) and est.mad() == pytest.approx((0.0, 0.0))
    assert lm.VanishingPointMirror(1000, 600, fallback_horizon_frac=0.4).vp() == pytest.approx((500.0, 240.0))


def test_vp_recovers_noisy_converging_lines_within_two_pixels():
    # 1920 x 1080, VP (1000, 540): the 9 lower rows 880..800 with alternating noise (slope error cancels, the line shifts by amp / 9)
    est = lm.VanishingPointMirror(1920, 1080)
    rows = list(range(880, 659, -10))
    for k in range(12):
        amp = 1.5 + 0.1 * (k % 3)

        def noisy(s):
            return [(1000.0 + s * (y - 540.0) + (amp if i % 2 == 0 else -amp), float(y)) for i, y in enumerate(rows)]

        assert est.update(noisy(-1.2), noisy(0.9))
    x, y = est.vp()
    assert abs(x - 1000.0) < 2.0 and abs(y - 540.0) < 2.0 and est.mad()[0] < 2.0


def test_vp_median_rejects_outliers_and_even_median_is_the_mean_of_the_middle_pair():
    est = _vp_est()
    _feed(est, 520, 240, 5)
    _feed(est, 700, 300, 4)
    assert est.vp() == pytest.approx((520.0, 240.0)) and est.mad() == pytest.approx((0.0, 0.0))
    _feed(est, 700, 300)
    assert est.vp() == pytest.approx((610.0, 270.0)) and est.mad() == pytest.approx((90.0, 30.0))
    assert lm.vp_median([5.0, 1.0, 3.0]) == 3.0 and lm.vp_median([4.0, 1.0, 3.0, 2.0]) == 2.5


def test_vp_window_keeps_the_last_accepted_results():
    est = _vp_est(window=5)
    _feed(est, 520, 240, 5)
    _feed(est, 600, 300)
    assert est.count() == 5 and est.vp() == pytest.approx((520.0, 240.0))
    _feed(est, 600, 300, 2)
    assert est.vp() == pytest.approx((600.0, 300.0))
    _feed(est, 600, 300, 2)
    assert est.vp() == pytest.approx((600.0, 300.0)) and est.mad() == pytest.approx((0.0, 0.0)) and est.count() == 5


def test_vp_rejections_leave_the_state_alone():
    est = _vp_est()
    _feed(est, 520, 240, 5)
    before = est.vp()
    assert not est.update(_through(500, 100, -0.5), _through(500, 100, 0.5))        # row 100 < 0.30 H
    assert not est.update(_through(500, 400, -0.5), _through(500, 400, 0.5))        # row 400 > 0.60 H
    assert not est.update(_through(1100, 300, -1.0), _through(1100, 300, 0.75))     # column 1100 > W
    assert not est.update(_through(-50, 300, -1.0), _through(-50, 300, 0.75))       # column -50 < 0
    par = lambda dx: [(300.0 + dx + 0.5 * (600 - y), float(y)) for y in VP_ROWS]
    assert not est.update(par(0), par(400))                                          # parallel
    assert not est.update([(160.0, 600.0), (200.0, 560.0)], _through(520, 240, 0.75))   # one point in the lower 40 %
    assert not est.update(None, _through(520, 240, 0.75)) and not est.update(_through(520, 240, -1.0), None)
    assert not est.update(_through(520, 240, -1.0), [])
    assert not est.update([(100.0, 500.0), (120.0, 500.0), (140.0, 500.0)], _through(520, 240, 0.75))   # one row
    assert est.count() == 5 and est.vp() == before


def test_vp_band_edges_are_accepted():
    assert _vp_est().update(_through(500, 180, -0.5), _through(500, 180, 0.5))
    b = _vp_est()
    assert b.update(_through(500, 360, -0.5), _through(500, 360, 0.5))
    assert b.update(_through(0, 300, -1.0), _through(0, 300, 0.75))


def test_vp_fits_only_the_lower_forty_percent():
    left = _through(520, 240, -1.0)
    bent = [(x + 300.0, y) if i >= 3 else (x, y) for i, (x, y) in enumerate(left)]
    est = _vp_est()
    for _ in range(5):
        assert est.update(bent, _through(520, 240, 0.75))
    assert est.vp() == pytest.approx((520.0, 240.0), abs=1e-6)
    a, b = lm.lower_line(left)
    assert (a, b) == pytest.approx((760.0, -1.0)) and a + b * 360.0 == pytest.approx(400.0)
    assert lm.lower_line(left[:2]) is None
    assert lm.lower_line(list(reversed(left)))[1] == pytest.approx(-1.0)


def test_vp_fixed_override_reset_and_validation():
    est = _vp_est()
    est.set_fixed(510, 250)
    assert est.vp() == (510.0, 250.0) and est.is_established() and est.count() == 0
    _feed(est, 520, 240, 5)
    assert est.vp() == (510.0, 250.0)
    est.clear_fixed()
    assert est.vp() == pytest.approx((520.0, 240.0))
    est.reset()
    assert est.count() == 0 and est.vp() == pytest.approx((500.0, 270.0))
    for bad in ((0, 600, {}), (1000, 600, {"window": 0}), (1000, 600, {"fallback_horizon_frac": 1.5})):
        with pytest.raises(ValueError):
            lm.VanishingPointMirror(bad[0], bad[1], **bad[2])


def test_virtual_lane_calibration_values_and_zero_width_at_the_horizon():
    v = lm.VirtualLaneMirror.from_calibration((500.0, 300.0), 100.0, 900.0, 1000, 600)
    left, right = v.lines(100.0)
    assert [p[1] for p in left] == [600.0, 500.0, 400.0, 348.0]
    assert [p[0] for p in left] == pytest.approx([100.0, 233.3333, 366.6667, 436.0], abs=1e-3)
    assert [p[0] for p in right] == pytest.approx([900.0, 766.6667, 633.3333, 564.0], abs=1e-3)
    assert (v.width_at(600.0), v.width_at(450.0), v.width_at(348.0)) == pytest.approx((800.0, 400.0, 128.0))
    assert v.width_at(300.0) == 0.0 and v.width_at(100.0) == 0.0
    assert [p[1] for p in v.lines(126.0)[0]] == [600.0, 474.0, 348.0]            # on the grid: no duplicate end row
    assert [p[1] for p in v.lines(1000.0)[0]] == [600.0, 348.0]
    with pytest.raises(ValueError):
        v.lines(0.0)


def test_virtual_lane_geometry_sign_convention_wider_at_the_bottom_and_centred_on_cx():
    v = lm.VirtualLaneMirror.from_geometry((500.0, 300.0), 1000, 600, 1.8, 1.5, 800.0)
    assert (v.x_l, v.x_r) == pytest.approx((320.0, 680.0))
    left, right = v.lines(50.0)
    widths = [r[0] - l[0] for l, r in zip(left, right)]
    assert all(w > 0 for w in widths) and widths == sorted(widths, reverse=True)       # y decreasing: narrower
    assert all(abs((l[0] + r[0]) / 2 - 500.0) < 1.0 for l, r in zip(left, right))
    for l, r in zip(left, right):                                                        # GeoCorridor: X = (u - cx) * camH / (y - horizonY)
        assert (l[0] - 500.0) * 1.5 / (l[1] - 300.0) == pytest.approx(-0.9, abs=1e-6)
        assert (r[0] - 500.0) * 1.5 / (r[1] - 300.0) == pytest.approx(0.9, abs=1e-6)
    base = v.width_at(600.0)
    assert base == pytest.approx(360.0) and v.width_at(510.0) == pytest.approx(252.0)
    g = lambda **k: lm.VirtualLaneMirror.from_geometry(k.pop("vp", (500.0, 300.0)), 1000, 600, k.pop("car", 1.8), k.pop("cam", 1.5), 800.0, **k)
    assert g(vp=(500.0, 250.0)).width_at(600.0) > base > g(vp=(500.0, 350.0)).width_at(600.0)     # higher horizon: wider
    assert g(car=2.0).width_at(600.0) > base > g(cam=1.8).width_at(600.0)


def test_virtual_lane_fy_only_enters_as_fx_over_fy_and_bad_arguments_raise():
    a = lm.VirtualLaneMirror.from_geometry((500.0, 300.0), 1000, 600, fy=800.0)
    b = lm.VirtualLaneMirror.from_geometry((500.0, 300.0), 1000, 600, fy=2663.0)
    assert (a.x_l, a.x_r) == pytest.approx((b.x_l, b.x_r))
    wide = lm.VirtualLaneMirror.from_geometry((500.0, 300.0), 1000, 600, fy=800.0, fx=880.0)
    assert wide.width_at(600.0) == pytest.approx(a.width_at(600.0) * 1.1)
    for bad in (dict(vp=(500.0, 600.0), fy=800.0), dict(vp=(500.0, 300.0), fy=0.0), dict(vp=(500.0, 300.0), fy=800.0, car_width_m=0.0)):
        with pytest.raises(ValueError):
            lm.VirtualLaneMirror.from_geometry(bad.pop("vp"), 1000, 600, **bad)
    with pytest.raises(ValueError):
        lm.VirtualLaneMirror.from_calibration((500.0, 300.0), 900.0, 100.0, 1000, 600)
    assert lm.VirtualLaneMirror.from_calibration((500.0, 570.0), 100.0, 900.0, 1000, 600).lines(10.0) == ([], [])   # end row 618 > 600


PL_VP = (500.0, 300.0)
PL_VIRTUAL = lm.VirtualLaneMirror.from_calibration(PL_VP, 350.0, 650.0, 1000, 600)       # width = y - 300 (210 at y_ref = 510)


def _pl(s, dx=0.0):
    return _through(500.0, 300.0, s, PL_ROWS, dx)


def _zig(lane):
    return [(x + (12.0 if i % 2 == 0 else -12.0), y) for i, (x, y) in enumerate(lane)]


def _pl_apply(lanes, lead=None, virtual=PL_VIRTUAL, **kw):
    out, reasons = lm.LanePlausibilityMirror(**kw).apply(lanes, PL_VP, virtual, lead)
    return out, {k: v for k, v in reasons.items() if v}


def test_plausibility_constants_defaults_and_reason_keys():
    assert (lm.PLAUS_TOL_VP_PX, lm.PLAUS_MIN_WIDTH_RATIO, lm.PLAUS_MAX_WIDTH_RATIO, lm.PLAUS_TOL_J_PX) == (60.0, 0.9, 2.6, 6.0)
    assert lm.PLAUS_Y_REF_FRAC == 0.85 and lm.PLAUS_REASONS == ("vp", "jitter", "width", "lead_truncated", "lead_empty")
    lp = lm.LanePlausibilityMirror()
    assert (lp.tol_vp_px, lp.min_width_ratio, lp.max_width_ratio, lp.tol_j_px) == (60.0, 0.9, 2.6, 6.0)
    out, reasons = lp.apply([_pl(-0.75), _pl(0.75)], PL_VP, PL_VIRTUAL, None)
    assert out == [_pl(-0.75), _pl(0.75)] and reasons == {k: 0 for k in lm.PLAUS_REASONS}
    assert lp.apply([], PL_VP, PL_VIRTUAL, (0, 0, 1000, 600)) == ([], {k: 0 for k in lm.PLAUS_REASONS})
    for bad in (dict(tol_vp_px=0.0), dict(tol_j_px=-1.0), dict(min_width_ratio=2.0, max_width_ratio=1.0)):
        with pytest.raises(ValueError):
            lm.LanePlausibilityMirror(**bad)


def test_plausibility_vp_distance_rule_and_parameter():
    vertical = [(100.0, float(y)) for y in PL_ROWS]
    ego_l, ego_r, far, near = _pl(-0.75), _pl(0.75), _pl(1.5, 80.0), _pl(1.5, 40.0)
    out, reasons = _pl_apply([vertical, ego_l, ego_r, far, near])
    assert out == [ego_l, ego_r, near] and reasons == {"vp": 2}
    assert _pl_apply([ego_l, ego_r, near], tol_vp_px=30.0)[0] == [ego_l, ego_r]
    assert _pl_apply([ego_l, ego_r, near], tol_vp_px=50.0)[0] == [ego_l, ego_r, near]
    short = [(100.0, 340.0), (100.0, 320.0), (100.0, 300.0)]           # no lower line: not judged
    assert _pl_apply([short]) == ([short], {})


def test_plausibility_jitter_rule_and_quadratic_rms():
    zigzag = _zig(_pl(-1.5))
    ego_l, ego_r = _pl(-0.75), _pl(0.75)
    assert _pl_apply([zigzag, ego_l, ego_r]) == ([ego_l, ego_r], {"jitter": 1})
    assert _pl_apply([zigzag, ego_l, ego_r], tol_j_px=20.0) == ([zigzag, ego_l, ego_r], {})
    assert 11.0 < lm.quadratic_rms(zigzag) < 12.0
    curve = [(300.0 + 0.001 * (y - 450.0) ** 2, float(y)) for y in PL_ROWS]
    assert lm.quadratic_rms(curve) == pytest.approx(0.0, abs=1e-6)
    assert lm.quadratic_rms(curve[:3]) is None and lm.quadratic_rms([(100.0, 400.0)] * 5) is None


def test_plausibility_width_rule_drops_the_pair_and_the_ratios_are_parameters():
    nl, nr, adj = _pl(-0.25), _pl(0.25), _pl(1.5, 40.0)
    assert _pl_apply([nl, nr, adj]) == ([adj], {"width": 2})
    wl, wr = _pl(-1.75), _pl(1.75)
    assert _pl_apply([wl, wr]) == ([], {"width": 2})
    assert _pl_apply([wl, wr], max_width_ratio=3.6) == ([wl, wr], {})
    assert _pl_apply([nl, nr], min_width_ratio=0.4) == ([nl, nr], {})
    assert _pl_apply([nl]) == ([nl], {})                                   # one side only: not judged
    far = _pl(-1.5, -40.0)
    out, reasons = _pl_apply([far, _pl(-0.75), _pl(0.75), adj])
    assert len(out) == 4 and reasons == {}


def test_plausibility_ego_pair_helpers():
    ego_l, ego_r = _pl(-0.75), _pl(0.75)
    lanes = [_pl(1.5, 40.0), ego_r, ego_l, _pl(-1.5, -40.0)]
    assert lm.plausibility_ego_indices(lanes, 1000.0, 510.0) == (2, 1)
    assert lm.plausibility_ego_pair(lanes, 1000.0, 510.0) == (ego_l, ego_r)
    assert lm.plausibility_ego_pair([ego_l], 1000.0, 510.0) == (ego_l, None)
    assert lm.plausibility_ego_indices([], 1000.0, 510.0) == (-1, -1)
    assert lm.plausibility_ego_indices([ego_r, ego_l[:2], ego_l], 1000.0, 510.0) == (2, 0)


def test_plausibility_lead_box_truncation_and_dropped_lane():
    ego_l, ego_r, adj = _pl(-0.75), _pl(0.75), _pl(1.5, 40.0)
    out, reasons = _pl_apply([ego_l, ego_r, adj], lead=(420.0, 380.0, 580.0, 470.0, 0.9, "car"))
    assert out == [ego_l[:6], ego_r[:6], adj] and reasons == {"lead_truncated": 2}
    assert _pl_apply([ego_l, ego_r], lead=(600.0, 400.0, 700.0, 470.0)) == ([ego_l, ego_r[:4]], {"lead_truncated": 1})
    far = [(500.0, 340.0), (500.0, 320.0), (500.0, 300.0)]
    out, reasons = _pl_apply([far, ego_l, ego_r], lead=(420.0, 250.0, 580.0, 470.0))
    assert out == [ego_l[:6], ego_r[:6]] and reasons == {"lead_truncated": 3, "lead_empty": 1}
    assert _pl_apply([ego_l, ego_r], lead=(0.0, 380.0, 100.0, 470.0)) == ([ego_l, ego_r], {})
    assert _pl_apply([ego_l], lead=(410.0, 380.0, 410.0, 420.0)) == ([ego_l], {})            # y < y2 is strict: the point on the bottom edge stays
    assert _pl_apply([ego_l], lead=(410.0, 380.0, 410.0, 421.0)) == ([ego_l[:5]], {"lead_truncated": 1})


def test_plausibility_rules_run_in_order():
    near_zig = _zig(_pl(-0.1))                       # would make a too narrow pair with ego_r, but the jitter rule removes it first
    ego_l, ego_r = _pl(-0.75), _pl(0.75)
    assert _pl_apply([near_zig, ego_l, ego_r]) == ([ego_l, ego_r], {"jitter": 1})


def test_plausibility_geometry_virtual_lane_is_used_like_a_calibrated_one():
    sl, sr = _pl(-1.5), _pl(1.5)                    # 630 px at y_ref: 3.0 x the calibrated 210, 2.5 x the car-width corridor 252
    geo = lm.VirtualLaneMirror.from_geometry(PL_VP, 1000, 600, 1.8, 1.5, 800.0)
    assert _pl_apply([sl, sr], virtual=geo) == ([sl, sr], {})
    assert _pl_apply([sl, sr]) == ([], {"width": 2})


def test_plausibility_accepts_numpy_lanes_and_returns_float_tuples():
    arr = np.array(_pl(-0.75))
    out, _ = lm.LanePlausibilityMirror().apply([arr, np.array(_pl(0.75))], PL_VP, PL_VIRTUAL, None)
    assert out[0] == _pl(-0.75) and all(isinstance(v, float) for p in out[0] for v in p)
