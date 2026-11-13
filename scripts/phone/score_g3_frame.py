"""Per-frame ego-lane agreement (G3) between the phone lanes (lanes.csv) and the CLRNet reference on the same video frames.

For every lane result of the run the clip frame at video_ms is resized to the bitmap the phone lane model saw (img_w x img_h),
CLRNet-R18 (PC, onnx) is run on it with the phone crop, and the ego pair (nearest lane left / right of the image centre at
y_ref = crop_top + 0.85 * crop_h) is compared: a side agrees when the mean |dx| over the shared rows (every 10 px up from
y_ref) is <= 0.04 * img_w; both missing agrees, one missing disagrees. A frame agrees when both sides agree.

  PYTHONPATH=<main repo>/src python scripts/phone/score_g3_frame.py --run RUN_DIR --clip CLIP.mp4 --clrnet clrnet-r18.onnx
         --crop-top-frac 0.17 --out OUT.json [--ref-cache REF.json]
  ... --offline-run OFFLINE.json instead of --run scores the PC baseline: {"items":[{"video_ms":int,"img_w":int,"img_h":int,
      "lanes":"x:y;x:y|x:y;x:y"}]}

PYTHONPATH must contain <repo>/src (adas_baselines.lane.rv3.clrnet_decode; needs numpy, cv2, onnxruntime, no torch). The crop is the
app CropSpec (CULane aspect 1640/590 from the top fraction, as AdasPipeline.runLaneModel). --ref-cache is a json
file {key: lanes string}; the reference is only recomputed for keys (video_ms, size, crop top) it does not have yet.
Lane encoding as in lanes.csv: image pixels, `x:y` points joined by `;`, lanes joined by `|`.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

Y_REF_FRAC = 0.85
TOL_FRAC = 0.04
STEP = 10


def parse_lanes(s: str) -> list[np.ndarray]:
    """'x:y;x:y|x:y;x:y' -> list of (N, 2) float arrays, each sorted by y descending; '' -> []."""
    s = (s or "").strip()
    if not s:
        return []
    out = []
    for lane in s.split("|"):
        pts = [tuple(float(v) for v in p.split(":")) for p in lane.split(";") if p.strip()]
        if not pts:
            continue
        a = np.array(pts, dtype=float).reshape(-1, 2)
        out.append(a[np.argsort(-a[:, 1], kind="stable")])
    return out


def encode_lanes(lanes) -> str:
    return "|".join(";".join(f"{x:.1f}:{y:.1f}" for x, y in np.asarray(ln).reshape(-1, 2)) for ln in lanes)


def x_at(lane: np.ndarray, y: float) -> float | None:
    """Linear interpolation of x at y inside the lane's y range, else None."""
    lane = np.asarray(lane, dtype=float).reshape(-1, 2)
    if len(lane) == 0:
        return None
    ys = lane[:, 1]
    if y < ys.min() or y > ys.max():
        return None
    order = np.argsort(ys, kind="stable")
    return float(np.interp(y, ys[order], lane[order, 0]))


def ego_pair(lanes, w: float, y_ref: float):
    """(left, right): among lanes with an x at y_ref, left = largest x < w/2, right = smallest x >= w/2 (None when absent)."""
    left = right = None
    xl = xr = None
    for ln in lanes:
        x = x_at(ln, y_ref)
        if x is None:
            continue
        if x < w / 2.0:
            if xl is None or x > xl:
                left, xl = ln, x
        elif xr is None or x < xr:
            right, xr = ln, x
    return left, right


def side_agree(a, b, y_ref: float, tol_px: float, step: int = STEP) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    a = np.asarray(a, dtype=float).reshape(-1, 2)
    b = np.asarray(b, dtype=float).reshape(-1, 2)
    if len(a) == 0 or len(b) == 0:
        return False
    y_min = max(a[:, 1].min(), b[:, 1].min())
    d = []
    y = float(y_ref)
    while y >= y_min:
        xa, xb = x_at(a, y), x_at(b, y)
        if xa is not None and xb is not None:
            d.append(abs(xa - xb))
        y -= step
    return bool(d) and float(np.mean(d)) <= tol_px


def frame_agree(run_lanes, ref_lanes, w: float, h: float, crop_top: float, crop_h: float) -> dict:
    y_ref = crop_top + Y_REF_FRAC * crop_h
    tol = TOL_FRAC * w
    rl, rr = ego_pair(run_lanes, w, y_ref)
    fl, fr = ego_pair(ref_lanes, w, y_ref)
    left = side_agree(rl, fl, y_ref, tol)
    right = side_agree(rr, fr, y_ref, tol)
    return {"left": left, "right": right, "agree": left and right}


def app_crop(w: int, h: int, top_frac: float) -> tuple[int, int]:
    """com.fa26ai71.adas.teach.CropSpec: crop height = min(h, int(w / (1640/590))), top = clamp(int(top_frac * h), 0, h - ch)."""
    ch = min(h, int(w / (1640.0 / 590.0)))
    return min(max(int(top_frac * h), 0), h - ch), ch


def summarize(rows) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0, "agree_rate": None, "left_rate": None, "right_rate": None}
    left = sum(bool(r["left"]) for r in rows)
    right = sum(bool(r["right"]) for r in rows)
    both = sum(bool(r["left"]) and bool(r["right"]) for r in rows)
    return {"n": n, "agree_rate": both / n, "left_rate": left / n, "right_rate": right / n}


def read_run_items(run_dir: Path) -> list[dict]:
    items = []
    with open(run_dir / "lanes.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["video_ms"] == "":
                continue
            items.append({"seq": int(r["seq"]), "video_ms": int(r["video_ms"]), "img_w": int(r["img_w"]),
                          "img_h": int(r["img_h"]), "lanes": r["lanes"]})
    return items


def read_offline_items(path: Path) -> list[dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return [{"seq": i, "video_ms": int(it["video_ms"]), "img_w": int(it["img_w"]), "img_h": int(it["img_h"]),
             "lanes": it["lanes"]} for i, it in enumerate(d["items"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="run directory with lanes.csv")
    src.add_argument("--offline-run", help="json of lanes per video_ms (PC baseline)")
    ap.add_argument("--clip", required=True); ap.add_argument("--clrnet", required=True)
    ap.add_argument("--crop-top-frac", type=float, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ref-cache")
    a = ap.parse_args()

    import cv2
    import onnxruntime as ort
    from adas_baselines.lane.rv3 import clrnet_decode as CD   # numpy only

    def clrnet_lanes(img, top, ch):
        # = scripts/lane/phone_pipeline_pc.clrnet_lanes (not imported: that module pulls torch): CULane-aspect crop, lower 320/590
        c0 = top + int(round(CD.CUT * ch / CD.ORI_H))
        x = cv2.resize(img[c0:top + ch], (800, 320), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        pred = sess.run(None, {"images": x.transpose(2, 0, 1)[None]})[0][0]
        W = img.shape[1]
        return [np.stack([ln[:, 0] * W / CD.ORI_W, top + ln[:, 1] * ch / CD.ORI_H], 1) for ln in CD.decode(pred)]

    items = read_run_items(Path(a.run)) if a.run else read_offline_items(Path(a.offline_run))
    cache_path = Path(a.ref_cache) if a.ref_cache else None
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path and cache_path.exists() else {}
    sess = ort.InferenceSession(a.clrnet, providers=["CPUExecutionProvider"])
    cap = cv2.VideoCapture(a.clip)
    if not cap.isOpened():
        raise SystemExit(f"cannot open clip {a.clip}")
    rows = []
    for it in items:
        w, h = it["img_w"], it["img_h"]
        top, ch = app_crop(w, h, a.crop_top_frac)
        key = f"{it['video_ms']}:{w}x{h}:{top}"
        if key not in cache:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(it["video_ms"]))
            ok, frame = cap.read()
            if not ok:
                raise SystemExit(f"cannot read frame at video_ms={it['video_ms']}")
            img = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
            cache[key] = encode_lanes(clrnet_lanes(img, top, ch))
        ag = frame_agree(parse_lanes(it["lanes"]), parse_lanes(cache[key]), w, h, top, ch)
        rows.append({"seq": it["seq"], "video_ms": it["video_ms"], "left": ag["left"], "right": ag["right"]})
    cap.release()
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    s = summarize(rows)
    out = {"run": a.run or a.offline_run, "clip": a.clip, **s,
           "params": {"y_ref_frac": Y_REF_FRAC, "tol_frac_w": TOL_FRAC, "step": STEP, "crop_top_frac": a.crop_top_frac},
           "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(s))


if __name__ == "__main__":
    main()
