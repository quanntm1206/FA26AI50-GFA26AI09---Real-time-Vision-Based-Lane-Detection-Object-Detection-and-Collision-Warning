"""carla_lanes_clrnet.py: crop geometry, lane mapping, lanes.csv / metrics.csv format, ego-pair stats (no model, no CARLA frames needed)."""
import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "carla"))
import carla_lanes_clrnet as C  # noqa: E402


def test_crop_top_is_clamped_to_zero():
    assert abs(C.V0 - (360 - 640 * math.tan(math.radians(3)))) < 1e-9 and abs(C.V0 - 326.4) < 0.1
    assert C.solve_top() < 0 and C.band_top() == 0
    assert "clamped to 0" in C.crop_text()


def test_to_frame_mapping():
    p = C.to_frame(np.array([[820.0, 590.0], [0.0, 270.0]]), 0)
    assert np.allclose(p, [[640.0, 720.0], [0.0, 270.0 * 720 / 590]])
    p = C.to_frame(np.array([[820.0, 590.0]]), 100)                      # top 100: y = 100 + 590 * 620 / 590
    assert np.allclose(p, [[640.0, 720.0]])


def test_encode_one_decimal_bottom_to_top():
    assert C.encode([[(1.04, 700.0), (2.0, 650.26)], [(3.0, 600.0)]]) == "1.0:700.0;2.0:650.3|3.0:600.0"


def test_vp_of_two_ego_lanes():
    left = [(500.0, 700.0), (600.0, 400.0)]
    right = [(780.0, 700.0), (680.0, 400.0)]
    x, y = C.vp_of([left, right])
    assert abs(x - 640.0) < 1e-6 and abs(y - 280.0) < 1e-6      # x = 500 + (700 - y) / 3 meets x = 780 - (700 - y) / 3 at y = 280
    assert C.vp_of([left]) is None
    assert C.vp_of([[(500.0, 700.0), (600.0, 400.0)], [(800.0, 700.0), (900.0, 400.0)]]) is None   # parallel


class _Sess:
    def run(self, _o, feed):
        assert feed["images"].shape == (1, 3, 320, 800) and feed["images"].dtype == np.float32
        return [np.zeros((1, 1))]


class _CD:
    @staticmethod
    def decode(_pred):
        # CULane coordinates (1640x590), bottom -> top; one left and one right ego lane
        return [np.array([[500.0, 590.0], [700.0, 300.0]]), np.array([[1140.0, 590.0], [940.0, 300.0]])]


def test_run_episode_format_and_stats(tmp_path):
    import cv2
    cap = tmp_path / "cap"
    ep = "ONC_PASS_Town01_x"
    (cap / "frames" / ep).mkdir(parents=True)
    for k in range(3):
        cv2.imwrite(str(cap / "frames" / ep / f"{k:06d}.jpg"), np.full((720, 1280, 3), 90, np.uint8))
    out = tmp_path / "out" / ep
    C.run_episode(_Sess(), cap, ep, 3, out, _CD, 0)
    m = list(csv.DictReader(open(out / "metrics.csv")))
    assert [(r["t_ns"], r["lane_seq"]) for r in m] == [("0", "1"), ("100000000", "2"), ("200000000", "3")]
    rows = list(csv.DictReader(open(out / "lanes.csv")))
    assert list(rows[0].keys()) == ["seq", "video_ms", "img_w", "img_h", "n_lanes", "lanes", "vp_x", "vp_y"]
    assert rows[1]["video_ms"] == "100" and rows[1]["img_w"] == "1280" and rows[1]["n_lanes"] == "2"
    first = rows[0]["lanes"].split("|")[0].split(";")
    assert first[0] == f"{500 * 1280 / 1640:.1f}:{590 * 720 / 590:.1f}"   # bottom point first
    assert rows[0]["vp_x"] != "" and rows[0]["vp_y"] != ""
    assert C.episode_stats(out / "lanes.csv") == {"frames": 3, "frames_with_lane": 3, "frames_with_ego_pair": 3}
    s = C.summarize({ep: [{"scenario": "ONC_PASS"}]}, tmp_path / "out", [ep], {}, "crop")
    assert s["scenarios"]["ONC_PASS"]["ego_pair_fraction"] == 1.0 and s["episodes"][ep]["frames"] == 3


def test_timing_check(tmp_path):
    rows = [{"t_s": k / 10} for k in range(5)]
    cam = tmp_path / "tracks.csv"
    cam.write_text("t_ns,video_ms\n100000000,100\n300000000,300\n")
    t = C.timing_check(rows, 5, cam)
    assert t["t_s_is_k_x100ms"] and t["count_match"] and t["cam_tracks_video_ms"]["all_multiples_of_100"]
    assert not C.timing_check([{"t_s": 0.0}, {"t_s": 0.15}], 2, None)["t_s_is_k_x100ms"]
