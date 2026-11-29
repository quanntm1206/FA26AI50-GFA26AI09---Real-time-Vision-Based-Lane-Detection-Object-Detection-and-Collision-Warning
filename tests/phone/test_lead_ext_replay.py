"""lead_ext_replay.py mirrors LeadExt / LeadSelector / LeadHold (amendment_7 P1, 7b P1b): same geometry as LeadExtTest.kt."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phone"))
import lead_ext_replay as L  # noqa: E402

W, H = 1920, 1080
LEFT = [(559, 873), (636, 821), (713, 770), (790, 718), (867, 667)]
RIGHT = [(1369, 873), (1290, 800), (1211, 728), (1132, 655), (1054, 583)]
VP = (W / 2, 0.45 * H)


def truck(i, cx, y, rng):
    return {"id": i, "cls": "truck", "x1": cx - 30, "y1": y - 50, "x2": cx + 30, "y2": y, "range": rng, "ttc": None, "level": 0}


def test_extension_matches_kotlin():
    assert abs(L.interp_x_ext(LEFT, 588, VP) - 907.6) < 0.1
    assert L.interp_x_ext(LEFT, 480, VP) is None
    assert L.interp_x_ext(LEFT, 700, VP) == L.interp_x(LEFT, 700)


def test_p1_drops_oncoming_truck_and_keeps_base():
    t = truck(1, 881, 588, 36.7)
    assert L.select([t], (LEFT, RIGHT), W, H, "base", None)["id"] == 1
    assert L.select([t], (LEFT, RIGHT), W, H, "p1", None) is None
    assert L.select([truck(1, 881, 588, 45.0)], (LEFT, RIGHT), W, H, "p1", None)["id"] == 1


def test_p1b_hold_and_fragments():
    assert L.LeadHold._inside_widened(truck(9, 881, 588, 36.7), (LEFT, RIGHT), VP)
    assert not L.LeadHold._inside_widened(truck(1, 860, 588, 36.7), (LEFT, RIGHT), VP)
    assert L.LeadHold._inside_widened(truck(1, 860, 588, 36.7), (LEFT, RIGHT))
    frag = [(1376, 641), (1396, 646)]
    assert L.ego_lane([LEFT, frag], W, H)[1] == frag
    assert L.ego_lane([LEFT, frag], W, H, L.P1B_MIN_LANE_POINTS) is None


def test_gated_level_on40():
    assert L.gated_level({"level": 1, "range": 39.2, "ttc": 1.62}) == 1  # 24.2 m/s: kept
    assert L.gated_level({"level": 1, "range": 41.0, "ttc": 3.0}) == 0
    assert L.gated_level({"level": 1, "range": 30.0, "ttc": 1.0}) == 0  # 30 m/s
