"""carla_lane_gt.py geometry / marking / min-points logic (no CARLA server)."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "carla"))
import carla_lane_gt as G  # noqa: E402


def _steps(ltype="Solid", rtype="Solid", width=3.5, yaw=0.0, n=61, neighbours=False):
    r = [-math.sin(math.radians(yaw)), math.cos(math.radians(yaw)), 0.0]
    f = [math.cos(math.radians(yaw)), math.sin(math.radians(yaw))]

    def lane(s, off=0.0, lt=ltype, rt=rtype):
        return {"loc": [f[0] * s + r[0] * off, f[1] * s + r[1] * off, 0.0], "right": r, "width": width, "ltype": lt, "rtype": rt}

    return [{"s": float(s), "ego": lane(s), "left": lane(s, -width, "Broken", "Solid") if neighbours else None,
             "right": lane(s, width, "Solid", "Broken") if neighbours else None} for s in range(n)]


def test_projection_pinhole_with_pitch():
    # ground point 20 m straight ahead of the camera (height 1.5, pitch 3 deg down): row = 360 + 640 * tan(atan(1.5/20) - 3 deg)
    cam = np.array([0.0, 0.0, 1.5])
    u, v, zc = G.project_points(np.array([[20.0, 0.0, 0.0]]), cam, 0.0)
    expect = 360 + 640 * math.tan(math.atan(1.5 / 20) - math.radians(3))
    assert abs(u[0] - 640) < 1e-6 and abs(v[0] - expect) < 1e-6 and zc[0] > 0
    # 1.75 m to the right at 20 m: u = 640 + 640 * x / zc
    u2, _, zc2 = G.project_points(np.array([[20.0, 1.75, 0.0]]), cam, 0.0)
    assert u2[0] > 640 and abs(u2[0] - (640 + 640 * 1.75 / zc2[0])) < 1e-6
    # yaw 90 deg: the same point in the rotated world (x -> y) lands on the same pixel
    u3, v3, _ = G.project_points(np.array([[0.0, 20.0, 0.0]]), cam, 90.0)
    assert abs(u3[0] - 640) < 1e-6 and abs(v3[0] - expect) < 1e-6


def test_straight_lane_rows_and_symmetry():
    cam, yaw, _ = G.camera_pose(0.0, 0.0, 0.0, 0.0)   # camera at x = 0.8
    pts = [np.array(p["loc"]) for p in [s["ego"] for s in _steps()] if True]
    direct, slots = G.labels_for_pose(_steps(), (0.0, 0.0, 0.0), 0.0)
    left, right = direct[1], direct[2]
    assert left is not None and right is not None
    # left boundary is left of centre, right boundary right; rows follow the pinhole math of the nearest / farthest kept point
    assert (left[:, 0] < 640).all() and (right[:, 0] > 640).all()
    d_near, d_far = 5.0 - G.CAM_FWD_M, 60.0 - G.CAM_FWD_M
    row = lambda d: 360 + 640 * math.tan(math.atan(1.5 / d) - math.radians(3))
    assert abs(left[:, 1].max() - row(d_near)) < 1e-6 and abs(left[:, 1].min() - row(d_far)) < 1e-6
    assert np.allclose(left[:, 1], right[:, 1])
    # slots in CULane coordinates: ego-left 1, ego-right 2, all points inside the model rows
    assert slots[1] is not None and slots[2] is not None and slots[0] is None and slots[3] is None
    assert slots[1][:, 1].min() >= 270 and slots[1][:, 1].max() <= 590


def test_marking_none_is_absent():
    direct, slots = G.labels_for_pose(_steps(ltype="NONE"), (0.0, 0.0, 0.0), 0.0)
    assert direct[1] is None and direct[2] is not None
    assert slots[1] is None and slots[2] is not None
    direct, slots = G.labels_for_pose(_steps(ltype="NONE", rtype="NONE"), (0.0, 0.0, 0.0), 0.0)
    assert all(d is None for d in direct) and all(s is None for s in slots)


def test_fewer_than_four_points_absent():
    cam = np.array([0.0, 0.0, 1.5])
    far = np.array([[x, 1.75, 0.0] for x in (10.0, 11.0, 12.0)])
    assert G.project_boundary(far, cam, 0.0) is None
    assert G.project_boundary(np.vstack([far, [13.0, 1.75, 0.0]]), cam, 0.0).shape == (4, 2)
    behind = np.array([[-x, 1.75, 0.0] for x in (3.0, 4.0, 5.0, 6.0, 7.0)])   # behind the camera: dropped
    assert G.project_boundary(behind, cam, 0.0) is None
    side = np.array([[10.0, 40.0 + i, 0.0] for i in range(6)])               # outside the image
    assert G.project_boundary(side, cam, 0.0) is None


def test_range_and_outer_lanes():
    pts = G.boundary_world_points(_steps(neighbours=True))
    assert min(p[0] for p in pts[1]) == 5.0 and max(p[0] for p in pts[1]) == 60.0 and len(pts[1]) == 56
    # outer-left is the neighbour's far (left) edge at y = -3.5 - 1.75, outer-right at +5.25
    assert np.allclose([p[1] for p in pts[0]], -5.25) and np.allclose([p[1] for p in pts[3]], 5.25)


def test_outer_lane_marking_none():
    steps = _steps(neighbours=True)
    for s in steps:
        s["left"]["ltype"] = "NONE"
    pts = G.boundary_world_points(steps)
    assert pts[0] == [] and len(pts[3]) == 56


def test_split_of():
    assert G.split_of("Town01") == "train" and G.split_of("Town02") == "heldout" and G.split_of("Town10HD") == "heldout"



def test_absent_slots_are_ignored_whole_slot():
    # Town01-like: right edge marking NONE -> ego-right absent -> ignore True; present slots not ignored
    _, slots = G.labels_for_pose(_steps(rtype="NONE"), (0.0, 0.0, 0.0), 0.0)
    assert G.ignore_flags(slots) == [True, False, True, True]
    _, slots = G.labels_for_pose(_steps(neighbours=True), (0.0, 0.0, 0.0), 0.0)
    assert G.ignore_flags(slots) == [s is None for s in slots]
    # the row writer carries the flags in the v2 "ignore" field, ignore_below_y untouched
    import json
    import a57_label_common as C
    row = json.loads(C.row_json("a.jpg", "ep", 0, slots, "carla", ignore=G.ignore_flags(slots)))
    assert row["ignore"] == [s is None for s in slots] and row["ignore_below_y"] == [None] * 4
    assert json.loads(C.row_json("a.jpg", "ep", 0, slots, "bdd"))["ignore"] == [False] * 4
