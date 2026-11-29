import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "carla"))
import radar_fuse as rf  # noqa: E402

CAM = {"fx": 640.0, "fy": 640.0, "cx": 640.0, "cy": 360.0, "pitch_down_deg": 3.0}


def box_for(az_c, alt_c, half_az=0.05, half_alt=0.03):
    """Pixel box (x1, y1, x2, y2) around a radar direction (az right, alt up) for CAM."""
    x1, x2 = (640 + 640 * math.tan(az_c + s * half_az) for s in (-1, 1))
    pd_rad = math.radians(3.0)
    y1, y2 = (360 + 640 * math.tan(-pd_rad - (alt_c + s * half_alt)) for s in (1, -1))
    return (x1, y1, x2, y2)


def test_picks_target_not_ground():
    box = box_for(0.0, -0.05)
    target = [[-8.0, 20.0, 0.00, -0.05], [-8.2, 20.4, 0.01, -0.04], [-7.9, 20.2, -0.01, -0.06]]
    ground = [[0.0, 35.0, 0.0, -0.05], [0.0, 60.0, 0.02, -0.04]]   # inside the box, farther away, velocity 0
    outside = [[-5.0, 10.0, 0.5, -0.05]]                            # nearer but outside the horizontal span
    rng, vr, lat = rf.fuse_box(target + ground + outside, box, CAM)
    assert rng == 20.2 and vr == -8.0
    assert abs(lat - 20.2 * math.sin(0.0)) < 0.2


def test_nearest_cluster_over_ground_when_ground_is_nearer():
    box = box_for(0.0, -0.05)
    ground_near = [[0.0, 6.0, 0.0, -0.05], [0.0, 6.5, 0.01, -0.05]]
    target = [[-8.0, 20.0, 0.0, -0.05], [-8.1, 20.5, 0.0, -0.05]]
    rng, vr, _ = rf.fuse_box(ground_near + target, box, CAM)
    assert rng == 6.25 and vr == 0.0   # the nearest-depth cluster wins by definition of the spec


def test_lateral_sign_left_negative():
    box = box_for(-0.1, -0.05)
    pts = [[-9.0, 30.0, -0.1, -0.05], [-9.0, 30.5, -0.1, -0.05]]
    _, _, lat = rf.fuse_box(pts, box, CAM)
    assert lat < 0 and abs(lat - 30.25 * math.sin(-0.1)) < 1e-9


def test_empty_and_single_point_nan():
    box = box_for(0.0, -0.05)
    assert all(math.isnan(v) for v in rf.fuse_box([], box, CAM))
    assert all(math.isnan(v) for v in rf.fuse_box([[-8.0, 20.0, 0.0, -0.05]], box, CAM))          # 1 point < 2
    assert all(math.isnan(v) for v in rf.fuse_box([[-8.0, 20.0, 0.0, -0.05], [-8.0, 30.0, 0.0, -0.05]], box, CAM))  # 10 m apart


def test_altitude_filter():
    box = box_for(0.0, -0.05)
    pts = [[-8.0, 20.0, 0.0, 0.2], [-8.0, 20.5, 0.0, 0.2]]   # far above the box
    assert all(math.isnan(v) for v in rf.fuse_box(pts, box, CAM))


def test_fuse_tracks_overrides_range_and_keeps_camera_elsewhere():
    box = box_for(0.0, -0.05)
    tr = pd.DataFrame({"video_ms": [0, 100, 200], "x1": [box[0]] * 3, "y1": [box[1]] * 3, "x2": [box[2]] * 3, "y2": [box[3]] * 3,
                       "range_m": [25.0, 24.0, 23.0], "v2m_m": [25.0, 24.0, 23.0]})
    hit = [[-8.0, 20.0, 0.0, -0.05], [-8.0, 20.4, 0.0, -0.05]]
    t = np.array([0.0, 100.0, 200.0])
    pts = [np.array(hit), np.empty((0, 4)), np.array(hit)]
    out = rf.fuse_tracks(tr, t, pts, CAM)
    assert out["range_m"].tolist() == [20.2, 24.0, 20.2]
    assert out["v2m_m"].tolist() == [20.2, 24.0, 20.2]
    assert out["cam_range_m"].tolist() == [25.0, 24.0, 23.0]
    assert out["radar_range_m"].isna().tolist() == [False, True, False]
    assert out["radar_vr_mps"].iloc[0] == -8.0


def test_fuse_tracks_no_radar_tick_within_tolerance():
    box = box_for(0.0, -0.05)
    tr = pd.DataFrame({"video_ms": [1000], "x1": [box[0]], "y1": [box[1]], "x2": [box[2]], "y2": [box[3]],
                       "range_m": [25.0], "v2m_m": [25.0]})
    out = rf.fuse_tracks(tr, np.array([0.0]), [np.array([[-8.0, 20.0, 0.0, -0.05], [-8.0, 20.4, 0.0, -0.05]])], CAM)
    assert math.isnan(out["radar_range_m"].iloc[0]) and out["range_m"].iloc[0] == 25.0
