"""amendments 31 / 32: box-height jitter of a detection / track source, one method for every source.

Boxes of consecutive frames are linked into chains by greedy IoU (>= 0.5, highest first, one-to-one), independent of any tracker id, so
raw detector boxes, tracker boxes and phone logs are measured the same way. For every chain point with a full centred 7-frame window the
residual = h - (least-squares line of h over the window evaluated at the centre); jitter = MAD x 1.4826 of the residuals, plus the share
of |residual| > 5 px.
Input CSV: video_ms, x1, y1, x2, y2 (extra columns ignored; rows with predicted == 1 are dropped). Frame = rint(video_ms * fps / 1000).

  python scripts/phone/box_jitter.py --csv a.csv b.csv ... [--fps 10]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    ua = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ub = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (ua[:, None] + ub[None, :] - inter + 1e-9)


def frames_of(df: pd.DataFrame, fps: float = 10.0) -> dict[int, np.ndarray]:
    if "predicted" in df:
        df = df[df.predicted == 0]
    f = (df.video_ms * fps / 1000).round().astype(int)
    return {int(k): g[["x1", "y1", "x2", "y2"]].to_numpy(float) for k, g in df.assign(_f=f).groupby("_f")}


def residuals(fr: dict[int, np.ndarray], win: int = 7, link_iou: float = 0.5) -> np.ndarray:
    chains: dict[int, list] = {}
    nxt = 0
    prev_boxes, prev_ids, prev_f = None, None, None
    for f in sorted(fr):
        b = fr[f]
        ids = np.full(len(b), -1)
        if prev_boxes is not None and prev_f == f - 1 and len(prev_boxes) and len(b):
            m = iou_matrix(prev_boxes, b)
            pairs = sorted(((i, j) for i in range(m.shape[0]) for j in range(m.shape[1]) if m[i, j] >= link_iou), key=lambda p: -m[p])
            used = set()
            for i, j in pairs:
                if prev_ids[i] in used or ids[j] >= 0:
                    continue
                ids[j] = prev_ids[i]
                used.add(prev_ids[i])
        for j in range(len(b)):
            if ids[j] < 0:
                ids[j] = nxt
                nxt += 1
            chains.setdefault(int(ids[j]), []).append((f, b[j, 3] - b[j, 1]))
        prev_boxes, prev_ids, prev_f = b, ids, f
    half = win // 2
    out = []
    for c in chains.values():
        if len(c) < win:
            continue
        fs = np.array([x[0] for x in c])
        hs = np.array([x[1] for x in c], float)
        for i in range(half, len(c) - half):
            if fs[i + half] - fs[i - half] != win - 1:
                continue
            x = fs[i - half:i + half + 1] - fs[i]
            _, icpt = np.polyfit(x, hs[i - half:i + half + 1], 1)
            out.append(hs[i] - icpt)
    return np.asarray(out, float)


def jitter(res: np.ndarray) -> dict:
    if not len(res):
        return {"n": 0, "mad": None, "gt5": None}
    return {"n": int(len(res)), "mad": float(1.4826 * np.median(np.abs(res - np.median(res)))), "gt5": float((np.abs(res) > 5).mean())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--fps", type=float, default=10.0)
    a = ap.parse_args(argv)
    res = np.concatenate([residuals(frames_of(pd.read_csv(p), a.fps)) for p in a.csv] or [np.zeros(0)])
    print(json.dumps(jitter(res)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
