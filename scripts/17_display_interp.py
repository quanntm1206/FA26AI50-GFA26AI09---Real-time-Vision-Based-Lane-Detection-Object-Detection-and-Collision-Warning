"""E4b-B: does extrapolating boxes to the frame on screen beat holding the last model result? (PC simulation)

  python scripts/17_display_interp.py [--start-s 228 --dur-s 60 --k 3 6 10]

Reference: D1 (.pt, config.yaml) + ByteTrack on every 30 fps frame of S1. Low-rate model: a separate D1 + ByteTrack
fed only every k-th frame; its result of frame f is on screen from frame f+k to f+2k-1 (one model period of latency).
Shown boxes: `hold` = that result as is; `extrap` = each box moved by the velocity of its track (two latest results of
the same id, per ms of video time) to the shown frame's time, capped at HORIZON_MS (same rule as Live.kt OverlayView).
Metrics on shown frames: recall of reference boxes / precision of shown boxes (one-to-one greedy IoU >= 0.5, class
ignored), mean IoU of matched pairs. Gate (protocol_e4b_gpu_lane_display.json): at k = 6, extrap >= hold on recall and
mean IoU.
"""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.cls_eval import iou_matrix  # noqa: E402
from adas.config import file_sha256, load_config  # noqa: E402
from adas.detect import Detector  # noqa: E402

HORIZON_MS = 500.0
IOU_THR = 0.5
GATE_K = 6


def frames(video: Path, start_s: float, dur_s: float, size):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
    n = int(round(dur_s * cap.get(cv2.CAP_PROP_FPS)))
    for _ in range(n):
        ok, bgr = cap.read()
        if not ok:
            break
        yield (
            cap.get(cv2.CAP_PROP_POS_MSEC),
            cv2.resize(bgr, tuple(size), interpolation=cv2.INTER_AREA),
        )
    cap.release()


def match(ref: list, shown: list):
    """-> (matched, n_ref, n_shown, sum IoU of matched)"""
    if not ref or not shown:
        return 0, len(ref), len(shown), 0.0
    m = iou_matrix(np.array(ref, float), np.array(shown, float))
    used_r, used_s, s = set(), set(), 0.0
    for i, j in sorted(
        np.argwhere(m >= IOU_THR).tolist(), key=lambda ij: -m[ij[0], ij[1]]
    ):
        if i in used_r or j in used_s:
            continue
        used_r.add(i), used_s.add(j)
        s += m[i, j]
    return len(used_r), len(ref), len(shown), s


def extrapolate(
    res: dict, prev: dict, t_res: float, t_prev: float, t_now: float
) -> list:
    """res/prev: track_id -> box of the latest / previous model result"""
    out = []
    dt = min(t_now - t_res, HORIZON_MS)
    for tid, b in res.items():
        b = np.asarray(b, float)
        if tid in prev and t_res > t_prev:
            b = b + (b - np.asarray(prev[tid], float)) / (t_res - t_prev) * dt
        out.append(b.tolist())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--video",
        default=os.environ.get(
            "A73_VIDEO", "{drive}/adas/a73/video/LaneTeach_20261004_082052.mp4"
        ),
    )
    ap.add_argument("--start-s", type=float, default=228.0)
    ap.add_argument("--dur-s", type=float, default=60.0)
    ap.add_argument("--k", type=int, nargs="+", default=[3, 6, 10])
    a = ap.parse_args()
    video = Path(a.video.replace("{drive}", HERE.anchor.rstrip("\\/")))
    cfg = load_config(HERE / "config.yaml")
    fr = list(frames(video, a.start_s, a.dur_s, cfg["lane"]["frame_size"]))
    ref_det = Detector(cfg)
    ref = [[o["box"] for o in ref_det.step(bgr)] for _, bgr in fr]
    res = {
        "protocol": "protocols/protocol_e4b_gpu_lane_display.json",
        "video": str(video),
        "video_sha256": file_sha256(video),
        "start_s": a.start_s,
        "dur_s": a.dur_s,
        "frames": len(fr),
        "frame_size": cfg["lane"]["frame_size"],
        "detector_sha256": ref_det.sha256,
        "horizon_ms": HORIZON_MS,
        "ref_boxes": int(sum(map(len, ref))),
        "k": {},
    }
    for k in a.k:
        det = Detector(cfg)
        model = {}  # frame index -> (t_ms, {track_id: box})
        for f in range(0, len(fr), k):
            model[f] = (fr[f][0], {o["track_id"]: o["box"] for o in det.step(fr[f][1])})
        acc = {m: np.zeros(4) for m in ("hold", "extrap")}
        for g in range(2 * k, len(fr)):
            f = (g - k) // k * k  # latest model frame whose result is on screen at g
            t_res, cur = model[f]
            t_prev, prev = model.get(f - k, (t_res, {}))
            shown = {
                "hold": list(cur.values()),
                "extrap": extrapolate(cur, prev, t_res, t_prev, fr[g][0]),
            }
            for m, boxes in shown.items():
                acc[m] += match(ref[g], boxes)
        res["k"][str(k)] = {
            m: {
                "recall": v[0] / v[1],
                "precision": v[0] / v[2],
                "mean_iou": v[3] / max(1, v[0]),
                "matched": int(v[0]),
                "n_ref": int(v[1]),
                "n_shown": int(v[2]),
            }
            for m, v in acc.items()
        }
        print(k, json.dumps(res["k"][str(k)]))
    g = res["k"].get(str(GATE_K))
    res["gate_display_pass"] = bool(
        g
        and g["extrap"]["recall"] >= g["hold"]["recall"]
        and g["extrap"]["mean_iou"] >= g["hold"]["mean_iou"]
    )
    out = (
        HERE
        / "outputs"
        / (
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_display_interp"
        )
    )
    out.mkdir(parents=True)
    (out / "display_interp.json").write_text(json.dumps(res, indent=1))
    print(
        "gate_display_pass",
        res["gate_display_pass"],
        "wrote",
        out / "display_interp.json",
    )


if __name__ == "__main__":
    main()
