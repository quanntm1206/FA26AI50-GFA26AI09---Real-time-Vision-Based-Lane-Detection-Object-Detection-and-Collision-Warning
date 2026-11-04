import importlib.util
import math
from pathlib import Path

_p = Path(__file__).resolve().parents[2] / "scripts" / "lane" / "culane_curve_subset.py"
_spec = importlib.util.spec_from_file_location("culane_curve_subset", _p)
ccs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ccs)


def _line(pts):
    return " ".join(f"{x} {y}" for x, y in pts)


def test_straight_slanted_lane_scores_zero():
    pts = [(100 + 0.7 * (590 - y), y) for y in range(590, 270, -10)]
    assert ccs.image_score(_line(pts)) < 1e-6


def test_parabola_deviation_matches_closed_form():
    # x = c (y - 430)^2 over y 270..590: chord is vertical at x = c*160^2, max deviation at y = 430 -> c*160^2
    c = 0.002
    pts = [(c * (y - 430) ** 2, y) for y in range(590, 269, -10)]
    assert math.isclose(ccs.image_score(_line(pts)), c * 160 ** 2, rel_tol=1e-9)


def test_points_above_cut_ignored_and_short_lanes_skipped():
    curved_top = [(500, 590), (500, 400), (500, 300), (900, 200), (1200, 100)]  # bend only above CUT
    assert ccs.image_score(_line(curved_top)) < 1e-6
    assert ccs.image_score(_line([(0, 590), (900, 500)])) == 0.0


def test_image_score_is_max_over_lanes():
    straight = [(800, y) for y in range(590, 270, -10)]
    c = 0.001
    bent = [(c * (y - 430) ** 2, y) for y in range(590, 269, -10)]
    assert math.isclose(ccs.image_score(_line(straight) + "\n" + _line(bent)), c * 160 ** 2, rel_tol=1e-9)
