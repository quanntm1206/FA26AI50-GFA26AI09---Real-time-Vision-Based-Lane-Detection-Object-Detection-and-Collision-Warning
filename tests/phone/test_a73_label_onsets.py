import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phone"))
import a73_label_onsets as m  # noqa: E402

SEG = "20261004_082052"
FPS = 10


def make_video(path, secs=3, w=160, h=90):
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    assert wr.isOpened()
    for i in range(secs * FPS):
        wr.write(np.full((h, w, 3), (i * 3) % 255, np.uint8))
    wr.release()


def make_run(root, name, levels, step_ms=100, box=True):
    rows = []
    for i, lv in enumerate(levels):
        rows.append({"frame_id": i, "video_ms": i * step_ms, "track_id": 1, "is_lead": 1, "level": lv, "ttc_s": 2.5,
                     "x1": 20 if box else np.nan, "y1": 20, "x2": 80, "y2": 60})
        rows.append({"frame_id": i, "video_ms": i * step_ms, "track_id": 2, "is_lead": 0, "level": 2, "ttc_s": 1.0,
                     "x1": 0, "y1": 0, "x2": 5, "y2": 5})
    d = root / name
    d.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(d / "tracks.csv", index=False)
    return d


def test_onset_detection_only_zero_to_one(tmp_path):
    d = make_run(tmp_path, f"T_{SEG}", [1, 1, 0, 0, 2, 2, 1, 0, 1])
    tr = pd.read_csv(d / "tracks.csv")
    # first row starts at level 1 (no onset); 0 -> 2 at 0.4 s; 0 -> 1 at 0.8 s; 2 -> 1 is not an onset
    assert m.onsets_of(tr) == [0.4, 0.8]


def test_onset_uses_max_level_per_video_ms(tmp_path):
    tr = pd.DataFrame({"video_ms": [0, 0, 100, 100], "is_lead": [1, 1, 1, 1], "level": [0, 0, 0, 1]})
    assert m.onsets_of(tr) == [0.1]


def test_union_merges_close_keeps_far():
    cl = m.merge_onsets([("a", 10.0), ("b", 10.5), ("a", 20.0), ("b", 22.0)], ["a", "b"])
    assert [c["t_s"] for c in cl] == [10.0, 20.0, 22.0]
    assert cl[0]["in"] == {"a": 1, "b": 1}
    assert cl[1]["in"] == {"a": 1, "b": 0}
    assert cl[2]["in"] == {"a": 0, "b": 1}


def run_all(tmp_path, lv_a, lv_b, ego=None):
    ra, rb = tmp_path / "ra", tmp_path / "rb"
    ra.mkdir()
    rb.mkdir()
    make_run(ra, f"base_T_{SEG}_S6v10r0", lv_a)
    make_run(rb, f"T_{SEG}", lv_b)
    vroot, edir = tmp_path / "vid", tmp_path / "ego"
    vroot.mkdir()
    edir.mkdir()
    make_video(vroot / f"LaneTeach_{SEG}.mp4")
    if ego is not None:
        ego.to_csv(edir / f"a73_{SEG}.csv", index=False)
    out = tmp_path / "out"
    df = m.run({"A": ra, "B": rb}, out, vroot, edir, None, 5.0, 5.0)
    return df, out


def test_clip_length_clamped_and_outputs(tmp_path):
    lv_a = [0] * 10 + [1] * 5 + [0] * 15  # onset at 1.0 s
    lv_b = [0] * 12 + [1] * 3 + [0] * 15  # onset at 1.2 s -> merged
    df, out = run_all(tmp_path, lv_a, lv_b)
    assert len(df) == 1
    assert list(df.columns) == ["onset_id", "segment", "t_s", "speed_kmh", "imu_min_along_3s", "imu_brake_2ms2",
                                "in_A", "in_B", "clip", "label", "threat_developed", "note"]
    assert df.loc[0, "in_A"] == 1 and df.loc[0, "in_B"] == 1
    cap = cv2.VideoCapture(str(out / df.loc[0, "clip"]))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    assert w == 960
    assert abs(n - 3 * FPS) <= 2  # clamped to the 3 s video (not pre+post = 10 s)
    assert (out / "README.md").is_file() and (out / "sample20.csv").is_file()
    assert "IVBSS" in (out / "README.md").read_text(encoding="utf-8")
    assert pd.read_csv(out / "labels.csv").shape[0] == 1


def test_overlay_without_box_does_not_crash():
    fr = np.zeros((90, 160, 3), np.uint8)
    out = m.draw_overlay(fr, None, 1.0, float("nan"))
    assert out.shape == (90, 160, 3)
    row = pd.Series({"level": 2, "ttc_s": np.nan, "x1": np.nan, "y1": 1, "x2": 5, "y2": 5})
    m.draw_overlay(fr, row, 1.0, 30.0)
    assert fr[0, 0].tolist() == [0, 0, 255]  # red border at level >= 1


def test_imu_brake_flag_and_pre_clamp(tmp_path):
    ms = np.arange(0, 3000, 100)
    along = np.zeros(len(ms))
    along[(ms >= 1200) & (ms <= 1500)] = -2.5
    ego = pd.DataFrame({"video_ms": ms, "speed_mps": 10.0, "along_mps2": along})
    lv = [0] * 10 + [1] * 5 + [0] * 15
    df, _ = run_all(tmp_path, lv, [0] * 30, ego)
    assert df.loc[0, "imu_brake_2ms2"] == 1
    assert df.loc[0, "imu_min_along_3s"] == -2.5
    assert abs(df.loc[0, "speed_kmh"] - 36.0) < 1e-6
    assert df.loc[0, "in_A"] == 1 and df.loc[0, "in_B"] == 0


def test_sample_is_deterministic_20pct():
    ids = [f"id{i:02d}" for i in range(50)]
    s = m.sample_ids(ids)
    assert len(s) == 10 and s == m.sample_ids(list(reversed(ids)))
