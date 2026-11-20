"""A73 in-domain pseudo-labels for the lane student (app_fps_protocol_v1 amendment_12 D1).

For every A73 frame of eval_split.csv with split == pool, a session that is not excluded (default: 20261004_130656, the clip of every
phone run) and a session name that starts with "2026" (VID_* rows are other cameras): the app lane input (crop rows
[top + round(270 * ch / 590), top + ch) of the full-width frame, cv2 INTER_LINEAR to 800x320, BGR) is saved as a JPEG, CLRNet-R18 runs on
the same input and its lanes (CULane 1640x590 coordinates of the crop) are mapped to the student's 4 slots:
ego-left = the nearest lane whose x at the bottom row (y 590, linear fit of the 6 lowest points) is < 820, ego-right = the nearest >= 820,
outer-left / outer-right next. Output: <out>/img/<session>/<video_ms>.jpg + <out>/labels.jsonl rows
{"img", "session", "video_ms", "val", "slots": [[[x, y], ...] | null] * 4}. "val" = session == --val-session (held out, reported only).

  python scripts/lane/a73_pseudo_labels.py --split-csv <eval_split.csv> --frames-root <a73_drive_20261004> --clrnet clrnet-r18.onnx --out D:/...
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phone"))
from score_g3_frame import app_crop  # noqa: E402

ORI_W, ORI_H, CUT = 1640, 590, 270
IN_W, IN_H = 800, 320
N_SLOTS = 4


def input_rows(top: int, ch: int) -> int:
    """First image row of the lane model input, as QnnLaneRuntime / lane_replay.lane_input_rows."""
    return top + int(np.floor(CUT * ch / ORI_H + 0.5))


def bottom_x(lane: np.ndarray) -> float:
    """x at y = 590 (CULane bottom) from a linear fit x(y) of the 6 lowest points (2 points: the line through them)."""
    p = lane[np.argsort(-lane[:, 1])][:6]
    if len(p) < 2 or np.ptp(p[:, 1]) < 1e-6:
        return float(p[0, 0])
    k, b = np.polyfit(p[:, 1], p[:, 0], 1)
    return float(k * ORI_H + b)


def assign_slots(lanes: list[np.ndarray]) -> list[np.ndarray | None]:
    """[outer-left, ego-left, ego-right, outer-right] by the bottom x vs the image centre (820); extra lanes are dropped."""
    xs = [(bottom_x(l), l) for l in lanes if len(l) >= 2]
    left = sorted([t for t in xs if t[0] < ORI_W / 2], key=lambda t: -t[0])   # nearest first
    right = sorted([t for t in xs if t[0] >= ORI_W / 2], key=lambda t: t[0])
    slots: list[np.ndarray | None] = [None] * N_SLOTS
    if left:
        slots[1] = left[0][1]
    if len(left) > 1:
        slots[0] = left[1][1]
    if right:
        slots[2] = right[0][1]
    if len(right) > 1:
        slots[3] = right[1][1]
    return slots


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split-csv", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--clrnet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude-session", action="append", default=None)
    ap.add_argument("--val-session", default="20261004_132657")
    ap.add_argument("--crop-top-frac", type=float, default=0.17)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    import cv2
    import onnxruntime as ort
    from adas_baselines.lane.rv3 import clrnet_decode as CD

    excl = set(a.exclude_session or ["20261004_130656"])
    rows = [r for r in csv.DictReader(open(a.split_csv, newline="", encoding="utf-8-sig"))
            if r["split"] == "pool" and r["session"].startswith("2026") and r["session"] not in excl]
    if a.limit:
        rows = rows[: a.limit]
    sess = ort.InferenceSession(str(a.clrnet), providers=["CPUExecutionProvider"])
    a.out.mkdir(parents=True, exist_ok=True)
    n_ok = n_missing = 0
    lane_counts = [0] * N_SLOTS
    done: set[str] = set()
    lp = a.out / "labels.jsonl"
    if lp.exists():   # resume: keep the rows already written (an interrupted run), recount them
        for line in lp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                done.add(o["img"])
                n_ok += 1
                for i, s in enumerate(o["slots"]):
                    lane_counts[i] += s is not None
    with open(lp, "a", encoding="utf-8") as fo:
        for k, r in enumerate(rows):
            if (Path("img") / r["session"] / f"{int(r['video_ms']):08d}.jpg").as_posix() in done:
                continue
            img = cv2.imread(str(a.frames_root / r["frame_file"]))
            if img is None:
                n_missing += 1
                continue
            h, w = img.shape[:2]
            top, ch = app_crop(w, h, a.crop_top_frac)
            x = cv2.resize(img[input_rows(top, ch):top + ch], (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
            pred = sess.run(None, {"images": (x.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]})[0][0]
            slots = assign_slots(CD.decode(pred))
            rel = Path("img") / r["session"] / f"{int(r['video_ms']):08d}.jpg"
            (a.out / rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(a.out / rel), x, [cv2.IMWRITE_JPEG_QUALITY, 95])
            for i, s in enumerate(slots):
                lane_counts[i] += s is not None
            fo.write(json.dumps({"img": rel.as_posix(), "session": r["session"], "video_ms": int(r["video_ms"]),
                                 "val": r["session"] == a.val_session,
                                 "slots": [None if s is None else np.round(s, 2).tolist() for s in slots]}) + "\n")
            n_ok += 1
            if k % 500 == 0:
                print(f"{k}/{len(rows)}", flush=True)
    meta = {"frames": n_ok, "missing": n_missing, "lanes_per_slot": lane_counts, "excluded_sessions": sorted(excl),
            "val_session": a.val_session, "crop_top_frac": a.crop_top_frac, "clrnet": str(a.clrnet)}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
