import json

import cv2
import numpy as np

from geodepth.viz.render_video import render_sequence


def test_render_counts_frames_and_marks_dropped(tmp_path):
    imgs = tmp_path / "img"
    imgs.mkdir()
    for i in range(3):
        cv2.imwrite(str(imgs / f"{i:06d}.png"), np.zeros((50, 80, 3), np.uint8))
    par = tmp_path / "run" / "runtime" / "parallel"
    par.mkdir(parents=True)
    tr = {"frame_id": "0000_000000", "detections": [{"track_id": "1", "label": "car", "bbox_xyxy_px": [5, 10, 30, 40]}]}
    (par / "track_frames.jsonl").write_text(json.dumps(tr) + "\n", encoding="utf-8")
    (par / "lane_frames.jsonl").write_text("", encoding="utf-8")
    (par / "track_range_risk.jsonl").write_text("", encoding="utf-8")
    frames = []
    stats = render_sequence(imgs, tmp_path / "run", "0000", frames.append)
    assert stats == {"frames": 3, "with_data": 1, "dropped": 2} and len(frames) == 3


def test_render_from_video_source(tmp_path):
    from geodepth.viz.render_video import iter_frames, render_run

    vid = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 48))
    for _ in range(4):
        w.write(np.zeros((48, 80, 3), np.uint8))
    w.release()
    par = tmp_path / "run" / "runtime" / "parallel"
    par.mkdir(parents=True)
    tr = {"frame_id": "clip_000002", "detections": []}
    (par / "track_frames.jsonl").write_text(json.dumps(tr) + "\n", encoding="utf-8")
    for f in ("lane_frames.jsonl", "track_range_risk.jsonl"):
        (par / f).write_text("", encoding="utf-8")
    out = []
    stats = render_run(iter_frames(video=vid), tmp_path / "run", out.append)
    assert stats == {"frames": 4, "with_data": 1, "dropped": 3} and len(out) == 4
