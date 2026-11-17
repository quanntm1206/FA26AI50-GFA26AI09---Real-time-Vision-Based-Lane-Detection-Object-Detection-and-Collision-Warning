"""Tests of scripts/eval/teacher_cache.py: pure functions and CSV/JSON helpers on synthetic data (no GPU, no images)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
import teacher_cache as tc  # noqa: E402

NAMES = {0: "pedestrian", 1: "rider", 2: "car", 3: "truck", 4: "bus", 5: "motorcycle", 6: "bicycle"}


# ---- select_frames

def test_select_frames_example():
    assert tc.select_frames([0, 100, 900, 1000, 1500, 2600], 1000) == [0, 1000, 2600]


def test_select_frames_sorts_and_dedups():
    assert tc.select_frames([2600, 0, 1000, 1000, 100], 1000) == [0, 1000, 2600]


def test_select_frames_gap_is_from_last_kept():
    # 0 kept; 600 < 1000; 1200 >= 1000 kept; 1900 < 2200; 2200 >= 2200 kept
    assert tc.select_frames([0, 600, 1200, 1900, 2200], 1000) == [0, 1200, 2200]


def test_select_frames_empty_and_single():
    assert tc.select_frames([], 1000) == []
    assert tc.select_frames([5], 1000) == [5]


def test_select_frames_custom_interval():
    assert tc.select_frames([0, 100, 200, 300, 400], 200) == [0, 200, 400]


# ---- boxes_to_records

def test_boxes_to_records_filters_and_rounds():
    xyxy = np.array([[10.04, 20.06, 110.26, 220.94],
                     [1.0, 2.0, 3.0, 4.0],
                     [5.55, 6.65, 7.75, 8.85]])
    conf = np.array([0.91234, 0.049, 0.05])
    cls = np.array([2, 0, 6])
    recs = tc.boxes_to_records(xyxy, conf, cls, NAMES, 0.05)
    assert len(recs) == 2  # 0.049 < 0.05 dropped, 0.05 kept
    assert recs[0] == {"cls": "car", "conf": 0.9123, "x1": 10.0, "y1": 20.1, "x2": 110.3, "y2": 220.9}
    assert recs[1]["cls"] == "bicycle"
    assert recs[1]["conf"] == 0.05


def test_boxes_to_records_accepts_name_list_and_empty():
    names = ["pedestrian", "rider", "car"]
    recs = tc.boxes_to_records([[0, 0, 10, 10]], [0.5], [1], names, 0.1)
    assert recs[0]["cls"] == "rider"
    assert tc.boxes_to_records(np.zeros((0, 4)), np.zeros(0), np.zeros(0), NAMES, 0.05) == []


def test_boxes_to_records_all_dropped():
    assert tc.boxes_to_records([[0, 0, 1, 1]], [0.01], [0], NAMES, 0.05) == []


# ---- scale_boxes

def test_scale_boxes():
    recs = [{"cls": "car", "conf": 0.9, "x1": 100.0, "y1": 50.0, "x2": 200.0, "y2": 150.0}]
    out = tc.scale_boxes(recs, 0.5, 2.0)
    assert out == [{"cls": "car", "conf": 0.9, "x1": 50.0, "y1": 100.0, "x2": 100.0, "y2": 300.0}]
    assert recs[0]["x1"] == 100.0  # input untouched


def test_scale_boxes_identity_and_empty():
    recs = [{"cls": "bus", "conf": 0.5, "x1": 1.0, "y1": 2.0, "x2": 3.0, "y2": 4.0}]
    assert tc.scale_boxes(recs, 1, 1) == recs
    assert tc.scale_boxes([], 2, 3) == []


# ---- helpers

def test_parse_size():
    assert tc.parse_size("1280x720") == (1280, 720)
    assert tc.parse_size("960X544") == (960, 544)
    for bad in ("1280", "axb", "0x10", "10x-5"):
        with pytest.raises(ValueError):
            tc.parse_size(bad)


def test_read_detection_video_ms_uses_only_predicted_zero(tmp_path):
    p = tmp_path / "tracks.csv"
    p.write_text(
        "t_ns,frame_id,video_ms,track_id,cls,conf,x1,y1,x2,y2,range_m,v2m_m,ttc_s,level,is_lead,fuc_status,predicted\n"
        "1,0,0,1,car,0.9,0,0,1,1,,,,,0,,0\n"
        "2,1,33,1,car,0.9,0,0,1,1,,,,,0,,1\n"
        "3,2,66,2,car,0.8,0,0,1,1,,,,,0,,0\n"
        "4,3,66.0,3,car,0.8,0,0,1,1,,,,,0,,0\n",
        encoding="utf-8")
    assert tc.read_detection_video_ms(p) == [0, 66, 66]
    assert tc.select_frames(tc.read_detection_video_ms(p), 1000) == [0]


def test_read_img_size_first_row(tmp_path):
    p = tmp_path / "lanes.csv"
    p.write_text("t_ns,video_ms,img_w,img_h\n1,0,960,544\n2,33,640,480\n", encoding="utf-8")
    assert tc.read_img_size(p) == (960, 544)


def test_read_img_size_empty_raises(tmp_path):
    p = tmp_path / "lanes.csv"
    p.write_text("t_ns,video_ms,img_w,img_h\n", encoding="utf-8")
    with pytest.raises(ValueError):
        tc.read_img_size(p)


def test_read_image_list_skips_blank_and_comments(tmp_path):
    p = tmp_path / "list.txt"
    p.write_text("a.jpg\n\n# comment\n  b.jpg  \n", encoding="utf-8")
    assert tc.read_image_list(p) == ["a.jpg", "b.jpg"]


def test_write_json_and_resume(tmp_path):
    out = tmp_path / "sub" / "cache.json"
    params = {"mode": "clip", "weights_sha256": "abc", "imgsz": 960, "conf_min": 0.05}
    assert tc.load_resume(out, params, ["weights_sha256", "imgsz"]) is None
    tc.write_json(out, {"params": params, "frames": [{"video_ms": 0, "boxes": []}]})
    assert json.loads(out.read_text(encoding="utf-8"))["frames"][0]["video_ms"] == 0
    assert not (tmp_path / "sub" / "cache.json.tmp").exists()
    prev = tc.load_resume(out, params, ["weights_sha256", "imgsz"])
    assert prev["frames"] == [{"video_ms": 0, "boxes": []}]
    with pytest.raises(SystemExit):
        tc.load_resume(out, dict(params, imgsz=640), ["weights_sha256", "imgsz"])


def test_sha256_file(tmp_path):
    p = tmp_path / "w.bin"
    p.write_bytes(b"abc")
    assert tc.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_parser_defaults():
    a = tc.build_parser().parse_args(["clip", "--run", "r", "--clip", "c.mp4", "--weights", "w.pt", "--out", "o.json"])
    assert (a.every_ms, a.imgsz, a.conf_min) == (1000, 960, 0.05)
    b = tc.build_parser().parse_args(["images", "--list", "l.txt", "--weights", "w.pt", "--out", "o.json"])
    assert (b.imgsz, b.conf_min) == (960, 0.001)
