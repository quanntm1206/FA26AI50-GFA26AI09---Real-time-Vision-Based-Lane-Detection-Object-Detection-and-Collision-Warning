"""Tests of scripts/phone/render_ab_video.py (A/B demo video): a synthetic 2-second clip and fake run files, tmp_path only (numpy + cv2)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import render_ab_video as rv  # noqa: E402
import score_g3_frame as g3  # noqa: E402

CW, CH = 320, 180
TRACK_HEADER = "t_ns,frame_id,video_ms,track_id,cls,conf,x1,y1,x2,y2,range_m,v2m_m,ttc_s,level,is_lead,fuc_status,predicted\n"
NS0 = 1_000_000_005                      # t_ns of the frame at video_ms 0 is NS0 + video_ms * 1e6


def ns(ms):
    return NS0 + ms * 1_000_000


def lane_str(x_bottom, x_top, y0=180.0, y1=90.0):
    return g3.encode_lanes([np.array([[x_bottom, y0], [x_top, y1]])])


def make_run(d: Path, with_cutin=True):
    """lanes at 0 / 500 ms (left + right ego lane), tracks every 100 ms up to 1900 (lead 1 level 2, other 2, cut-in candidate 3),
    metrics.csv (t_ns <-> video_ms), events.csv with a cutin row on track 3 at video_ms 1000."""
    d.mkdir(parents=True, exist_ok=True)
    both = lambda dx: g3.encode_lanes([np.array([[96.0 + dx, 180.0], [110.0 + dx, 90.0]]), np.array([[224.0 + dx, 180.0], [210.0 + dx, 90.0]])])
    (d / "lanes.csv").write_text(
        "seq,video_ms,img_w,img_h,n_lanes,lanes\n" f"1,0,{CW},{CH},2,{both(0.0)}\n" f"2,500,{CW},{CH},2,{both(10.0)}\n", encoding="utf-8")
    rows = [TRACK_HEADER]
    for k, ms in enumerate(range(0, 2000, 100)):
        t = ns(ms)
        rows.append(f"{t},{k},{ms},1,car,0.9,80,45,160,90,12.5,,1.8,2,1,,0\n")
        rows.append(f"{t},{k},{ms},2,car,0.8,200,100,240,140,30.0,,,0,0,,0\n")
        rows.append(f"{t},{k},{ms},3,truck,0.7,10,100,40,150,18.0,,,0,0,,1\n")
    (d / "tracks.csv").write_text("".join(rows), encoding="utf-8")
    (d / "metrics.csv").write_text("t_ns,frame_id,video_ms\n" + "".join(f"{ns(ms)},{k},{ms}\n" for k, ms in enumerate(range(0, 2000, 100))),
                                   encoding="utf-8")
    ev = "t_ns,kind,detail\n" f"{ns(0)},state,SAFE\n"
    if with_cutin:
        ev += f"{ns(1000)},cutin,track=3;tlc=0.8;range=15.0\n"
    (d / "events.csv").write_text(ev, encoding="utf-8")
    return d


def make_hud(path: Path):
    """one HUD frame every 50 ms (0 .. 1950); the lane's bottom x is 100 + video_ms / 10, so the frame used is readable from the lane."""
    path.write_text("".join(json.dumps({"video_ms": ms, "lanes": lane_str(100.0 + ms / 10.0, 110.0 + ms / 10.0)}) + "\n"
                            for ms in range(0, 2000, 50)), encoding="utf-8")
    return path


def make_clip(path: Path, seconds=2, fps=30):
    import cv2
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (CW, CH))
    assert w.isOpened()
    for i in range(seconds * fps):
        w.write(np.full((CH, CW, 3), 60 + i, dtype=np.uint8))
    w.release()
    return path


def run_panel(tmp_path, label="F17", **kw):
    run = make_run(tmp_path / "run_a", **kw)
    return rv.load_file_panel(rv.parse_panel(f"label={label},run={run}"), (CW, CH), 0.17, 0.0, 2000.0)


def hud_panel(tmp_path, label="F18 HUD"):
    run = tmp_path / "run_a"
    if not run.exists():
        make_run(run)
    hud = make_hud(tmp_path / "hud_lanes.jsonl")
    return rv.load_file_panel(rv.parse_panel(f"label={label},hud={hud},tracks={run / 'tracks.csv'}"), (CW, CH), 0.17, 0.0, 2000.0)


# ---------------------------------------------------------------- pure parsing / geometry


def test_parse_segments():
    assert rv.parse_segments("330-390,440-500, 560-620") == [(330.0, 390.0), (440.0, 500.0), (560.0, 620.0)]
    assert rv.parse_segments("0.5-1.5") == [(0.5, 1.5)]
    for bad in ("", "330", "390-330", "10-10", "a-b", "-5-10"):
        with pytest.raises(ValueError):
            rv.parse_segments(bad)


def test_parse_panel():
    p = rv.parse_panel("label=F17 base,run=E:/runs/P/F17_r1")
    assert p["label"] == "F17 base" and p["run"] == "E:/runs/P/F17_r1" and p["hud"] is None and p["tracks"] is None
    q = rv.parse_panel("label=F18,hud=D:/x/hud_lanes.jsonl,tracks=E:/r/tracks.csv,size=1920x1080")
    assert q["hud"] == "D:/x/hud_lanes.jsonl" and q["tracks"] == "E:/r/tracks.csv" and q["size"] == (1920, 1080)
    for bad in ("run=x", "label=a", "label=a,bogus=1,run=x", "label=a,run", "label=a,run=x,size=big"):
        with pytest.raises(ValueError):
            rv.parse_panel(bad)


def test_segment_frames_count_and_times():
    fr = rv.segment_frames([(0.0, 0.5), (1.0, 1.5)], 30.0)
    assert len(fr) == 30
    assert fr[0] == (0, 0.0) and fr[14][0] == 14 and fr[15] == (30, 1000.0)
    assert len(rv.segment_frames([(330.0, 390.0), (440.0, 500.0), (560.0, 620.0)], 30.0)) == 3 * 60 * 30


def test_panel_geometry_scales_to_1920_wide_with_even_height():
    assert rv.panel_geometry(2, 1920, 1080) == (960, 540, 1920)
    assert rv.panel_geometry(3, 1920, 1080) == (640, 360, 1920)
    assert rv.panel_geometry(4, 1920, 1080) == (480, 270, 1920)
    pw, ph, ow = rv.panel_geometry(3, 1000, 333)           # 640 * 0.333 = 213.1 -> 213 -> 214
    assert (pw, ph, ow) == (640, 214, 1920) and ph % 2 == 0


def test_nearest_time_tie_and_gap():
    assert rv.nearest_time([0, 100], 50) == 0
    assert rv.nearest_time([0, 100], 51) == 100
    assert rv.nearest_time([0, 100], 5000, max_gap=1000) is None
    assert rv.nearest_time([], 0) is None


# ---------------------------------------------------------------- run files -> panel state


def test_run_panel_lanes_are_the_latest_result_not_after_the_frame(tmp_path):
    p = run_panel(tmp_path)
    assert p.state(-10.0)["lanes"] == []                       # nothing at or before the frame
    s0 = p.state(400.0)
    assert s0["lane_age_ms"] == pytest.approx(400.0) and len(s0["lanes"]) == 2
    s1 = p.state(600.0)
    assert s1["lane_age_ms"] == pytest.approx(100.0)
    left0 = min(s0["lanes"], key=lambda e: e[0][0, 0])[0]
    left1 = min(s1["lanes"], key=lambda e: e[0][0, 0])[0]
    assert left0[0, 0] == pytest.approx(96.0 / CW) and left1[0, 0] == pytest.approx(106.0 / CW)
    assert sorted(r for _, r in s0["lanes"]) == ["left", "right"]            # the ego pair
    assert p.state(2900.0)["lanes"] == []                                    # older than 2 s: not drawn


def test_run_panel_boxes_roles_lead_text_level_and_cutin(tmp_path):
    p = run_panel(tmp_path)
    s = p.state(900.0)
    roles = {b["track_id"]: b["role"] for b in s["boxes"]}
    assert roles == {1: "lead", 2: "other", 3: "other"} and s["cutin"] is False
    assert (s["lead_range_m"], s["lead_ttc_s"], s["level"]) == (12.5, 1.8, 2)
    lead = next(b for b in s["boxes"] if b["role"] == "lead")
    assert lead["box"] == pytest.approx((0.25, 0.25, 0.5, 0.5))              # normalized by the 320x180 bitmap
    c = p.state(1200.0)
    assert {b["track_id"]: b["role"] for b in c["boxes"]} == {1: "lead", 2: "other", 3: "cutin"} and c["cutin"] is True
    assert p.state(3500.0)["cutin"] is False                                 # 2 s hold elapsed
    assert p.state(1040.0)["track_ms"] == 1000                               # nearest tracks.csv frame
    far = p.state(5000.0)
    assert far["boxes"] == [] and far["track_ms"] is None and far["level"] == 0   # > 1 s from any tracks.csv frame


def test_run_without_cutin_rows_has_no_orange(tmp_path):
    p = run_panel(tmp_path, with_cutin=False)
    s = p.state(1200.0)
    assert s["cutin"] is False and all(b["role"] != "cutin" for b in s["boxes"])


def test_hud_panel_uses_the_nearest_hud_frame_and_the_given_tracks(tmp_path):
    p = hud_panel(tmp_path)
    s = p.state(1020.0)
    assert s["lane_age_ms"] == pytest.approx(20.0)                          # frame 1000 (20 ms) not 1050 (30 ms)
    assert s["lanes"][0][0][0, 0] == pytest.approx(200.0 / CW)
    assert s["has_tracks"] and s["level"] == 2 and s["cutin"] is True        # events.csv next to tracks.csv
    assert p.state(5000.0)["lanes"] == []                                    # HUD frames end at 1950 (> 1 s away)
    only_hud = rv.load_file_panel(rv.parse_panel(f"label=H,hud={tmp_path / 'hud_lanes.jsonl'}"), (CW, CH), 0.17, 0.0, 2000.0)
    st = only_hud.state(100.0)
    assert st["has_tracks"] is False and st["boxes"] == [] and len(st["lanes"]) == 1


def test_loading_keeps_only_the_segment_window(tmp_path):
    run = make_run(tmp_path / "run_a")
    p = rv.load_file_panel(rv.parse_panel(f"label=A,run={run}"), (CW, CH), 0.17, 0.0, 100.0)    # window 0 .. 100 ms (+ 5 s margin)
    assert p.info["lane_results_in_window"] == 2 and len(p.track_times) == 20
    q = rv.load_file_panel(rv.parse_panel(f"label=A,run={run}"), (CW, CH), 0.17, 600000.0, 660000.0)
    assert q.info["lane_results_in_window"] == 0 and q.info["lane_source_total"] == 2 and q.track_times == []
    st = q.state(600000.0)
    assert st["lanes"] == [] and st["boxes"] == [] and st["has_tracks"] is True


def test_missing_run_files_fail_closed(tmp_path):
    with pytest.raises(SystemExit):
        rv.load_file_panel(rv.parse_panel(f"label=A,run={tmp_path / 'nope'}"), (CW, CH), 0.17, 0.0, 1.0)
    run = make_run(tmp_path / "run_a")
    with pytest.raises(SystemExit):
        rv.load_file_panel(rv.parse_panel(f"label=A,run={run},tracks={tmp_path / 'nope.csv'}"), (CW, CH), 0.17, 0.0, 1.0)


# ---------------------------------------------------------------- drawing / layout


def test_render_frame_layout_and_colours(tmp_path):
    p1, p2 = run_panel(tmp_path, "F17"), hud_panel(tmp_path, "F18")
    frame = np.full((CH, CW, 3), 100, dtype=np.uint8)
    pw, ph, ow = rv.panel_geometry(2, CW, CH)
    assert (pw, ph, ow) == (960, 540, 1920)
    img = rv.render_frame(frame, [p1, p2], 1200.0, pw, ph)
    assert img.shape == (540, 1920, 3) and img.dtype == np.uint8
    # panel 1: lead box (0.25, 0.25, 0.5, 0.5) of 960 x 540 -> left edge x = 240; red; cut-in track 3 box (10..40, 100..150) orange
    assert tuple(img[200, 240]) == (0, 0, 255)
    assert tuple(img[200, 960 + 240]) == (0, 0, 255)                         # the HUD panel has the same tracks
    assert tuple(img[360, 600]) == (0, 200, 0)                               # track 2 (other): green, left edge x = 200 / 320 * 960 = 600
    assert any(tuple(img[y, 30]) == (0, 140, 255) for y in range(300, 450))  # track 3 left edge x = 10 / 320 * 960 = 30 is orange (cut-in)
    assert tuple(img[539 - 5, 940]) == (0, 0, 220)                           # level 2 banner (DANGER)
    assert tuple(img[539 - 35, 940]) == (0, 140, 255)                        # CUT-IN banner above it
    # the left ego lane of panel 1 (yellow, thick): the lanes.csv result at 500 ms, x = 110.7 / 320 * 960 = 332 at y = 450 (source y 150)
    row = img[450, 322:343]
    assert any(int(px[2]) > 150 and int(px[1]) > 150 and int(px[0]) < 120 for px in row)
    # panel 2 starts at x = 960: a separator line, then its own picture
    assert tuple(img[10, 959]) == (20, 20, 20)


def test_panel_without_tracks_has_no_banner_or_boxes(tmp_path):
    only_hud = rv.load_file_panel(rv.parse_panel(f"label=H,hud={make_hud(tmp_path / 'h.jsonl')}"), (CW, CH), 0.17, 0.0, 2000.0)
    frame = np.full((CH, CW, 3), 100, dtype=np.uint8)
    img = rv.draw_panel(frame, only_hud.state(100.0), "H", 100.0, 960, 540)
    assert tuple(img[535, 940]) == (100, 100, 100)
    assert not any(tuple(img[y, 240]) == (0, 0, 255) for y in range(540))


# ---------------------------------------------------------------- end to end


class FakeClrnet:
    """stands in for the CLRNet panel: one vertical lane at x = 0.5 for every frame."""
    label = "CLRNet-R18 (fake)"
    info = {"label": "CLRNet-R18 (fake)", "kind": "clrnet"}

    def state(self, t_ms, frame=None):
        st = rv.empty_state()
        st["lanes"] = [(np.array([[0.5, 1.0], [0.5, 0.5]]), "right")]
        return st


def read_video(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        n += 1
        shape = fr.shape
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n, shape, fps


def test_render_video_frame_count_and_panel_layout(tmp_path):
    clip = make_clip(tmp_path / "clip.mp4")
    panels = [run_panel(tmp_path, "A"), hud_panel(tmp_path, "B"), FakeClrnet()]
    out = tmp_path / "o" / "three.mp4"
    info = rv.render_video(clip, [(0.0, 0.5), (1.0, 1.5)], panels, out, codecs=("mp4v",))
    assert info["frames"] == 30 and info["codec"] == "mp4v" and info["short_segments"] == []
    assert info["panel_size"] == [640, 360] and info["output_size"] == [1920, 360]
    n, shape, fps = read_video(out)
    assert n == 30 and shape == (360, 1920, 3) and fps == pytest.approx(30.0)


def test_main_writes_video_readme_and_json(tmp_path, capsys):
    clip = make_clip(tmp_path / "clip.mp4")
    run = make_run(tmp_path / "run_a")
    hud = make_hud(tmp_path / "hud_lanes.jsonl")
    out = tmp_path / "out" / "ab.mp4"
    rv.main(["--clip", str(clip), "--segments", "0-0.5,1-1.5",
             "--panel", f"label=F17,run={run}", "--panel", f"label=F18 HUD,hud={hud},tracks={run / 'tracks.csv'}",
             "--codec", "mp4v", "--commit", "abc1234", "--out", str(out)])
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["frames"] == 30 and summary["output_size"] == [1920, 540] and summary["panels"] == ["F17", "F18 HUD"]
    n, shape, _ = read_video(out)
    assert n == 30 and shape == (540, 1920, 3)
    readme = (out.parent / "README.md").read_text(encoding="utf-8")
    for needle in ("F17", "F18 HUD", str(run), str(hud), "abc1234", "0-0.5 s", "1-1.5 s", "ab.mp4", "frames 0-14", "frames 30-44"):
        assert needle in readme
    meta = json.loads((out.parent / "ab.json").read_text(encoding="utf-8"))
    assert meta["commit"] == "abc1234" and meta["frames"] == 30 and "params" in meta and len(meta["panels"]) == 2
    assert meta["segments"][1] == {"start_s": 1.0, "end_s": 1.5, "frame_first": 30, "frame_last": 44}


def test_main_rejects_wrong_panel_count_and_bad_segments(tmp_path):
    clip = make_clip(tmp_path / "clip.mp4")
    run = make_run(tmp_path / "run_a")
    with pytest.raises(SystemExit):
        rv.main(["--clip", str(clip), "--segments", "0-1", "--panel", f"label=A,run={run}", "--out", str(tmp_path / "x.mp4")])
    with pytest.raises(SystemExit):
        rv.main(["--clip", str(clip), "--segments", "1-0", "--panel", f"label=A,run={run}", "--panel", f"label=B,run={run}",
                 "--out", str(tmp_path / "x.mp4")])
    assert not (tmp_path / "x.mp4").exists()


def test_segment_beyond_the_clip_is_reported_short(tmp_path):
    clip = make_clip(tmp_path / "clip.mp4")
    panels = [run_panel(tmp_path, "A"), hud_panel(tmp_path, "B")]
    info = rv.render_video(clip, [(1.5, 2.5)], panels, tmp_path / "s.mp4", codecs=("mp4v",))
    assert info["frames"] == 15
    assert info["short_segments"] == [{"segment": [1.5, 2.5], "frames_written": 15, "frames_expected": 30}]
