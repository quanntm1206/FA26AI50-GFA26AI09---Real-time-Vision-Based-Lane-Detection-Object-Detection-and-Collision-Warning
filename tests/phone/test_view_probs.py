"""amendment 58: scripts/phone/view_probs.py (per-row P(front) of 4-wheel rows). Synthetic data only; the real classifier test is skipped without the weights."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import view_probs as vp  # noqa: E402


def test_crop_box_pad_and_clamp():
    # box 100..200 x 50..150: width 100, height 100 -> 10 px pad on each side
    assert vp.crop_box(100, 50, 200, 150, 1920, 1080) == (90, 40, 210, 160)
    assert vp.crop_box(2, 3, 52, 103, 1920, 1080) == (0, 0, 57, 113)                # clamped at the top left
    assert vp.crop_box(1900, 1000, 1950, 1100, 1920, 1080) == (1895, 990, 1920, 1080)   # clamped at the bottom right
    assert vp.crop_box(10, 10, 12, 12, 1920, 1080) is None                          # < 4 px after the pad


def test_crop_96_shape_and_content():
    img = np.zeros((200, 300, 3), np.uint8)
    img[50:150, 100:200] = (10, 20, 30)
    c = vp.crop_96(img, 100, 50, 200, 150)
    assert c.shape == (96, 96, 3) and c.dtype == np.uint8
    assert tuple(c[48, 48]) == (10, 20, 30) and tuple(c[0, 0]) == (0, 0, 0)         # centre inside the box, corner in the pad
    assert vp.crop_96(img, 5, 5, 6, 6) is None


def frames(times):
    return [(t, np.full((4, 4, 3), i, np.uint8)) for i, t in enumerate(times)]


def test_iter_nearest_picks_nearest_frame_and_orders():
    fr = frames([0.0, 33.3, 66.6, 100.0, 133.3])
    got = list(vp.iter_nearest(iter(fr), [34.0, 120.0, 0.0, 34.0, 80.0]))
    assert [g[0] for g in got] == [0.0, 34.0, 80.0, 120.0]
    assert [int(g[2][0, 0, 0]) for g in got] == [0, 1, 2, 4]                       # 80 is 13.4 from 66.6 and 20 from 100 -> frame 2; 120 -> 133.3
    assert [g[1] for g in got] == [0.0, 33.3, 66.6, 133.3]


def test_iter_nearest_edges_and_exact_hit():
    fr = frames([100.0, 133.3])
    got = list(vp.iter_nearest(iter(fr), [50.0, 133.3, 500.0]))
    assert [g[0] for g in got] == [50.0, 133.3, 500.0]
    assert [g[1] for g in got] == [100.0, 133.3, 133.3]                            # before the first -> first; after the last -> last


class FakeClf:
    dev = "fake"

    def p_front(self, crops):
        return np.array([c.mean() / 255.0 for c in crops])


def test_run_one_with_synthetic_video(tmp_path):
    import cv2
    vid = tmp_path / "LaneTeach_x.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for i in range(20):
        f = np.zeros((240, 320, 3), np.uint8)
        f[60:180, 80:240] = 200
        w.write(f)
    w.release()
    run = tmp_path / "T_x"
    run.mkdir()
    rows = [(0, 1, "car", 80, 60, 240, 180), (100, 1, "car", 80, 60, 240, 180), (100, 2, "motorcycle", 80, 60, 240, 180),
            (500, 3, "truck", 0, 0, 20, 20), (500, 4, "bus", 10, 10, 11, 11), (900, 5, "van", 80, 60, 240, 180)]
    pd.DataFrame(rows, columns=["video_ms", "track_id", "cls", "x1", "y1", "x2", "y2"]).to_csv(run / "tracks.csv", index=False)
    meta = vp.run_one(run, vid, tmp_path / "out", FakeClf(), max_gap_ms=50.0, batch=2)
    out = pd.read_csv(tmp_path / "out" / "T_x" / "view_probs.csv")
    assert meta["rows_4wheel"] == 5 and meta["rows_crop_too_small"] == 1 and meta["rows_with_p_front"] == 4 and meta["rows_gap_gt_max"] == 0
    assert set(out.track_id) == {1, 3, 5}                                          # motorcycle and the tiny bus box are not classified
    assert sorted(out.video_ms) == [0, 100, 500, 900]
    full = out[out.track_id == 1].p_front
    assert (full > 0.5).all()                                                      # crop inside the bright box (plus pad) is mostly bright
    assert float(out[out.track_id == 3].p_front.iloc[0]) < 0.5                     # dark corner
    assert list(out.columns) == ["video_ms", "track_id", "p_front"]


def test_far_frame_gets_no_probability(tmp_path):
    import cv2
    vid = tmp_path / "LaneTeach_y.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    for _ in range(5):
        w.write(np.zeros((64, 64, 3), np.uint8))
    w.release()                                                                    # frames at 0..400 ms
    run = tmp_path / "T_y"
    run.mkdir()
    pd.DataFrame([(5000, 1, "car", 5, 5, 40, 40)], columns=["video_ms", "track_id", "cls", "x1", "y1", "x2", "y2"]).to_csv(run / "tracks.csv", index=False)
    meta = vp.run_one(run, vid, tmp_path / "out", FakeClf(), max_gap_ms=50.0)
    assert meta["rows_gap_gt_max"] == 1 and meta["rows_with_p_front"] == 0
    assert len(pd.read_csv(tmp_path / "out" / "T_y" / "view_probs.csv")) == 0


@pytest.mark.skipif(not vp.MODEL_PATH.is_file(), reason="amendment 51b weights not present (E:/ path)")
def test_real_classifier_outputs_probabilities():
    pytest.importorskip("timm")
    clf = vp.ViewClassifier(device="cpu")
    rng = np.random.default_rng(0)
    p = clf.p_front([rng.integers(0, 255, (96, 96, 3), dtype=np.uint8) for _ in range(5)])
    assert p.shape == (5,) and np.all((p >= 0) & (p <= 1))
    one = clf.p_front([np.zeros((96, 96, 3), np.uint8)])
    again = clf.p_front([np.zeros((96, 96, 3), np.uint8), np.full((96, 96, 3), 255, np.uint8)])
    assert abs(one[0] - again[0]) < 1e-5                                           # batch-independent (eval mode)
