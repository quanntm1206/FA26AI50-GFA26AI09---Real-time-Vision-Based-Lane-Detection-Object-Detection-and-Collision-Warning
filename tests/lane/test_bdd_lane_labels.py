"""bdd_lane_labels.py: yellow / time-of-day filter, slot assignment, crop mapping (synthetic frames, no BDD data)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "lane"))
import a57_label_common as C  # noqa: E402
import bdd_lane_labels as B  # noqa: E402

if not B.PBE_PATH.exists():
    pytest.skip("phone_lane_bdd_eval.py not available", allow_module_level=True)
PBE = B.load_pbe()


def _lane(kind, direction="parallel", cat="lane"):
    return {"category": cat, "attributes": {"laneType": kind, "laneDirection": direction},
            "poly2d": [{"vertices": [[600, 700], [640, 400]], "types": "LL", "closed": False}]}


def _frame(labels, tod="daytime"):
    return {"name": "x.jpg", "attributes": {"timeofday": tod}, "labels": labels}


def test_filter_lane_type_and_time():
    assert B.is_candidate(_frame([_lane("double yellow")]), PBE)
    assert B.is_candidate(_frame([_lane("single yellow"), _lane("single white")], "dawn/dusk"), PBE)
    assert not B.is_candidate(_frame([_lane("single white")]), PBE)
    assert not B.is_candidate(_frame([_lane("double yellow")], "night"), PBE)
    assert not B.is_candidate(_frame([_lane("double yellow", direction="vertical")]), PBE)     # not parallel
    assert not B.is_candidate(_frame([_lane("crosswalk")]), PBE)
    assert not B.is_candidate(_frame([{"category": "car", "box2d": {}}]), PBE)


def test_slot_assignment_by_bottom_x():
    mk = lambda x: np.array([[x, 600.0], [x, 500.0], [x, 400.0]])   # full-frame px, vertical lane
    # full frame centre 640 -> CULane 820; lanes at x 400 / 560 (left) and 720 / 900 (right)
    slots = B.frame_slots([mk(400), mk(560), mk(720), mk(900)])
    xs = [None if s is None else float(s[0, 0]) for s in slots]
    assert xs == pytest.approx([400 * 1640 / 1280, 560 * 1640 / 1280, 720 * 1640 / 1280, 900 * 1640 / 1280])
    only_right = B.frame_slots([mk(900)])
    assert only_right[1] is None and only_right[2] is not None and only_right[0] is None and only_right[3] is None


def test_crop_mapping():
    assert C.crop_geometry(1280, 720) == (122, 460)
    p = C.full_to_culane(np.array([[640.0, 122.0 + 460 * 0.5], [128.0, 582.0], [640.0, 100.0], [640.0, 300.0]]), 1280, 720)
    # row 352 -> y 295; row 582 -> y 590 (kept, bottom of the crop); 100 above the crop and 300 -> y 228 (< 270) dropped
    assert p.shape == (2, 2)
    assert p[0] == pytest.approx([820.0, 295.0]) and p[1] == pytest.approx([128 * 1640 / 1280, 590.0])
    back = C.culane_to_full(p, 1280, 720)
    assert back[0] == pytest.approx([640.0, 352.0])


def test_lane_input_shape_and_rows():
    img = np.zeros((720, 1280, 3), np.uint8)
    img[333:582] = 255   # input_rows = 122 + round(270 * 460 / 590) = 333
    out = C.lane_input(img)
    assert out.shape == (320, 800, 3) and out.min() == 255


def test_lane_without_points_in_model_rows_gives_empty_slots():
    high = np.array([[600.0, 150.0], [620.0, 200.0], [640.0, 250.0]])   # above the model rows
    assert all(s is None for s in B.frame_slots([high]))



def _line(x0, x1, y0=700.0, y1=400.0, n=31):
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], 1)


def test_merge_parallel_close_lanes():
    a, b = _line(600, 640), _line(630, 670)            # mean |dx| 30 < 45 -> one average lane
    out, merges = B.merge_parallel([a, b])
    assert merges == 1 and len(out) == 1
    assert out[0][:, 0] == pytest.approx(np.interp(out[0][:, 1], a[::-1, 1], (a[::-1, 0] + b[::-1, 0]) / 2))
    c, d = _line(600, 640), _line(700, 740)            # 100 px apart -> kept
    out, merges = B.merge_parallel([c, d])
    assert merges == 0 and len(out) == 2
    # chain: three lanes 30 px apart merge pairwise (closest first), result is below the threshold of nothing left
    out, merges = B.merge_parallel([_line(600, 640), _line(630, 670), _line(780, 820)])
    assert merges >= 1 and len(out) <= 2
    # no common y range -> never merged
    out, merges = B.merge_parallel([_line(600, 610, 700, 600), _line(600, 610, 500, 400)])
    assert merges == 0 and len(out) == 2


def test_merge_ignores_lane_type_and_uses_common_range_only():
    near, far = _line(600, 640, 700, 400), _line(620, 700, 500, 300)   # common range y 400..500, dx 20..~46
    r = B._common_dx(near, far)
    assert r is not None and r[1].min() == pytest.approx(400.0) and r[1].max() == pytest.approx(500.0)
    assert r[0] == pytest.approx(np.mean(np.abs(r[2] - r[3])))


def test_drop_near_horizontal_lane():
    flat = np.array([[200.0, 500.0], [700.0, 540.0], [1100.0, 560.0]])    # dy 60 / dx 900 = 0.07
    ok = _line(600, 700)                                                   # dy 300 / dx 100
    edge = np.array([[600.0, 300.0], [600.0, 500.0]])                      # vertical: dx 0 -> kept
    assert B.is_flat(flat) and not B.is_flat(ok) and not B.is_flat(edge)
    assert not B.is_flat(np.array([[0.0, 0.0], [100.0, 30.0]]))            # ratio exactly 0.3 is kept
    out, st = B.qc_lanes([flat, ok])
    assert st == {"merges": 0, "flat_dropped": 1} and len(out) == 1
    assert out[0] == pytest.approx(ok)
