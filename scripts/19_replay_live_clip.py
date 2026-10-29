"""Re-render what the tablet showed in a live run, from its own log (screenrecord stalls while the GPU runs D1).

  python scripts/19_replay_live_clip.py --run outputs/<..._phone_live..._> OUT.mp4 [--dur-s 20]

The source video plays at 30 fps (1280x720, as the app's overlay frame). A logged result of video time v with measured
latency L appears on screen at video time v + L (playback is real time) and stays until the next one appears.
With display_interp (run.json) each box is moved by its track's velocity from the previous result to the shown time,
at most HORIZON_MS ahead -- the same rule as Live.kt OverlayView. Run-time privacy blocks (adas.overlay.anonymize);
run scripts/12_anonymize_clip.py on the output before publishing. Every frame is labelled as a replay.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.overlay import draw  # noqa: E402

HORIZON_MS = 500.0
W, H = 1280, 720


def to_draw(r: dict, boxes) -> dict:
    """app log record -> adas.overlay.draw input"""
    lane = r["lane"]
    return {
        **r,
        "corridor_rule": r.get("corridor_rule", "fixed"),
        "objects": [{**o, "box": b} for o, b in zip(r["objects"], boxes)],
        "lane": {
            "lanes": [{"pts": ln} for ln in lane["lanes"]],
            "ego_idx": lane["ego_idx"],
            "marking": lane["marking"],
            "events": [],
        },
    }


def shown_boxes(r: dict, prev, now_ms: float, interp: bool):
    vr = r["t_ns"] / 1e6
    if not interp or prev is None or vr <= prev["t_ns"] / 1e6:
        return [o["box"] for o in r["objects"]]
    vp = prev["t_ns"] / 1e6
    dt = max(0.0, min(now_ms - vr, HORIZON_MS))
    pb = {o["track_id"]: o["box"] for o in prev["objects"]}
    return [
        [b + (b - q) / (vr - vp) * dt for b, q in zip(o["box"], pb[o["track_id"]])]
        if o["track_id"] in pb
        else o["box"]
        for o in r["objects"]
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("out")
    ap.add_argument(
        "--video",
        default=None,
        help="default: run.json video on the PC copy (A73_VIDEO layout)",
    )
    ap.add_argument("--dur-s", type=float, default=20.0)
    a = ap.parse_args()
    run = Path(a.run)
    meta = json.loads((run / "run.json").read_text())
    host = json.loads((run / "host.json").read_text())
    recs = [
        json.loads(x)
        for x in (run / "frames.jsonl").read_text().splitlines()
        if x.strip()
    ]
    ready = np.array([r["t_ns"] / 1e6 + r["latency_ms"] for r in recs])
    interp = bool(meta.get("display_interp"))
    fps_model = meta["n_frames"] / meta["wall_s"]
    video = a.video or str(
        HERE.anchor.rstrip("\\/") + "/adas/a73/video/" + Path(meta["video"]).name
    )
    cap = cv2.VideoCapture(video)
    start_ms = recs[0]["t_ns"] / 1e6
    cap.set(cv2.CAP_PROP_POS_MSEC, start_ms)
    import imageio_ffmpeg

    ff = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{W}x{H}",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            a.out,
        ],
        stdin=subprocess.PIPE,
    )
    label = (
        f"REPLAY of tablet live log ({host.get('device', 'Tab S9 FE')}) | model {fps_model:.1f} fps, display 30 fps"
        + (" | boxes follow tracks" if interp else "")
    )
    n = 0
    while n < a.dur_s * 30:
        ok, bgr = cap.read()
        if not ok:
            break
        now = cap.get(cv2.CAP_PROP_POS_MSEC)
        img = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
        i = int(np.searchsorted(ready, now, side="right")) - 1
        if i >= 0:
            r = recs[i]
            img = draw(
                img,
                to_draw(r, shown_boxes(r, recs[i - 1] if i else None, now, interp)),
                blur=True,
            )
        cv2.rectangle(img, (0, H - 26), (W, H), (0, 0, 0), -1)
        cv2.putText(
            img,
            label,
            (8, H - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        ff.stdin.write(img.tobytes())
        n += 1
    ff.stdin.close()
    ff.wait()
    print(f"wrote {a.out}: {n} frames, {len(recs)} logged results, interp {interp}")


if __name__ == "__main__":
    main()
