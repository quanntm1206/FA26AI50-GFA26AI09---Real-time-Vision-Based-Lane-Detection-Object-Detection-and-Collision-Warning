"""pc_match_score.py (amendment 9): object / lead / onset agreement of a phone run with the PC reference on hand-made csv files."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phone"))
import pc_match_score as S  # noqa: E402

COLS = ["t_ns", "frame_id", "video_ms", "track_id", "cls", "conf", "x1", "y1", "x2", "y2", "range_m", "v2m_m", "ttc_s", "level",
        "is_lead", "fuc_status", "predicted"]


def write(p: Path, rows):
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, COLS)
        w.writeheader()
        for r in rows:
            w.writerow({**{c: "" for c in COLS}, **r})


def row(t, tid, x1, y1, x2, y2, lead=0, ttc="", level=0, pred=0):
    return {"t_ns": t * 1_000_000, "video_ms": t, "track_id": tid, "cls": "car", "conf": 0.9, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "ttc_s": ttc, "level": level, "is_lead": lead, "predicted": pred}


def test_score(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    pc = tmp_path / "pc.csv"
    # PC: two cars per frame, lead TTC 3.0 then 2.5 (level 1 onset at 1100 ms)
    write(pc, [row(1000, 1, 100, 100, 200, 200, 1, 3.0, 0), row(1000, 2, 500, 100, 560, 160),
               row(1100, 1, 100, 100, 200, 200, 1, 2.5, 1), row(1100, 2, 500, 100, 560, 160)])
    # phone: frames 30 ms off, finds car 1 (lead, ttc 2.8 / 2.0) and a false box; misses car 2
    write(run / "tracks.csv", [row(1030, 7, 102, 101, 201, 199, 1, 2.8, 0), row(1030, 8, 900, 300, 960, 360),
                               row(1130, 7, 102, 101, 201, 199, 1, 2.0, 1, pred=1), row(1130, 8, 900, 300, 960, 360, pred=1)])
    with open(run / "metrics.csv", "w", newline="") as fh:
        fh.write("t_ns,video_ms\n1030000000,1030\n1130000000,1130\n")
    with open(run / "events.csv", "w", newline="") as fh:
        fh.write("t_ns,kind,detail\n1130000000,warning,track=7;range=9;ttc=2.0;level=1\n")
    r = S.score(run, pc, 0.0, 10.0, labels={"real": [[1.0, 1.5]], "false": []})
    assert r["pc_frames"] == 2
    assert r["object"]["recall"] == 0.5 and r["object"]["precision"] == 0.5
    assert r["lead"]["lead_agree"] == 1.0
    assert abs(r["lead"]["ttc_mae_s"] - 0.35) < 1e-9
    assert r["onsets"]["pc"] == [1.1] and r["onsets"]["phone"] == [1.13] and r["onsets"]["matched"] == 1
    assert r["onsets"]["real_scenes_kept"] == 1 and r["onsets"]["false"] == 0
    assert abs(r["rate"]["det_frame_hz"] - 10.0) < 1e-6   # one detector frame (predicted == 0) in the 0.1 s window


def test_far_frames_are_skipped(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    pc = tmp_path / "pc.csv"
    write(pc, [row(1000, 1, 100, 100, 200, 200)])
    write(run / "tracks.csv", [row(1300, 7, 100, 100, 200, 200)])
    with open(run / "metrics.csv", "w", newline="") as fh:
        fh.write("t_ns,video_ms\n1300000000,1300\n")
    r = S.score(run, pc, 0.0, 10.0)
    assert r["pc_frames"] == 0 and r["pc_frames_skipped"] == 1
