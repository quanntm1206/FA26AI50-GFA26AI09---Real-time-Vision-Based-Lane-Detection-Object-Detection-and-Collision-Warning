"""PC replica of the LaneMarking phone pipeline on original images (no screen re-capture), to attribute phone errors.

UFLD-R18 ONNX (the app asset) on a CULane-aspect crop of the 1280x720 frame -> lanes decoded exactly like
UfldLaneDecoder.kt -> rv2.bdd_marking.ego_geometry / strip (f = 800) -> C16 ensemble ONNX + C4 gate (tau 0.5), single
frame (no vote). Images: the screen-test playlist (BDD100K val, reference-only).

  python scripts/lane/phone_pipeline_pc.py --playlist P.json --images DIR --ufld U.onnx --marking M.onnx --out O.json
         [--crop-top 0.17 | --crop-bottom] [--detector clrnet --clrnet C.onnx]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from adas_baselines.lane.rv2 import bdd_marking as B
from adas_baselines.lane.rv2 import marking_cnn_v5 as C
from adas_baselines.lane.rv3 import clrnet_decode as CD
from adas_baselines.lane.rv3 import fast_marking as F

GRID, ROWS, LANES = 200, 18, 4
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
C4 = {"k": 3, "t_min": 6, "rho": 0.5, "double_frac": 0.2, "o_solid": 0.6, "g_solid": 1.6, "g_broken": 0.8}


def parse_ufld_decode(decode: str) -> tuple[str, float | None]:
    """Return (mode, tau). mode in {full, local1, gate}; tau set only for gate."""
    if decode == "full":
        return "full", None
    if decode == "local1":
        return "local1", None
    if decode.startswith("gate:"):
        return "gate", float(decode.split(":", 1)[1])
    raise ValueError(f"unsupported ufld decode: {decode!r}")


def ufld_row_location(col: np.ndarray, decode: str = "full") -> tuple[float, bool]:
    """One row/lane column (GRID+1,). Returns (location_1indexed, dropped_by_gate).

    location 0 means absent (no-lane / gated). ``full`` matches historical UFLD decode.
    """
    mode, tau = parse_ufld_decode(decode)
    if int(np.argmax(col)) == GRID:
        return 0.0, False
    cells = col[:GRID]
    # full softmax over 200 cells (bit-identical path for mode=="full")
    p = np.exp(cells - cells.max())
    p /= p.sum()
    if mode == "full":
        return float((p * (np.arange(GRID) + 1)).sum()), False
    am = int(np.argmax(p))
    if mode == "local1":
        lo = max(0, am - 1)
        hi = min(GRID, am + 2)
        local = cells[lo:hi]
        pl = np.exp(local - local.max())
        pl /= pl.sum()
        return float((pl * (np.arange(lo, hi) + 1)).sum()), False
    # gate:<tau> — full expectation, drop when second-peak ratio > tau
    peak = float(p.max())
    mask = np.ones(GRID, dtype=bool)
    mask[max(0, am - 3) : min(GRID, am + 4)] = False
    second = float(p[mask].max()) if mask.any() else 0.0
    ratio = second / peak if peak > 0.0 else 0.0
    if tau is not None and ratio > tau:
        return 0.0, True
    return float((p * (np.arange(GRID) + 1)).sum()), False


def ufld_decode_logits(logits, decode: str, top: int, ch: int, W: int, *, dropped_out: list | None = None):
    """Decode UFLD logits (GRID+1, ROWS, LANES) → list of {\"pts\": ndarray}.

    decode: \"full\" | \"local1\" | \"gate:<tau>\". ``full`` is bit-identical to the
    historical decoder. If ``dropped_out`` is a one-slot list, store rows_dropped in [0].
    """
    arr = np.asarray(logits, dtype=np.float32).reshape(GRID + 1, ROWS, LANES)
    step = 799.0 / (GRID - 1.0)
    loc = np.zeros((ROWS, LANES))
    rows_dropped = 0
    for orow in range(ROWS):
        srow = ROWS - 1 - orow
        for ln in range(LANES):
            val, dropped = ufld_row_location(arr[:, srow, ln], decode)
            if dropped:
                rows_dropped += 1
            if val > 0:
                loc[orow, ln] = val
    out = []
    for ln in range(LANES):
        if (loc[:, ln] > 0).sum() <= 2:
            continue
        pts = []
        for r in range(ROWS):
            if loc[r, ln] <= 0:
                continue
            cx = loc[r, ln] * step * 1640.0 / 800.0 - 1.0
            cy = 590.0 - r * 20.0 - 1.0
            mx, my = cx / 1640.0 * 799.0, cy / 590.0 * 287.0           # model px (modelWidth-1, modelHeight-1)
            pts.append((mx * (W - 1.0) / 799.0, top + my * (ch - 1.0) / 287.0))   # CameraFrameGeometry.modelToOriginal
        out.append({"pts": np.array(pts)})
    if dropped_out is not None:
        dropped_out[:] = [rows_dropped]
    return out


def ufld_lanes(sess, img, top, ch, decode: str = "full"):
    H, W = img.shape[:2]
    crop = img[top:top + ch]
    x = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (800, 288), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
    logits = sess.run(None, {"images": x})[0].reshape(GRID + 1, ROWS, LANES)
    return ufld_decode_logits(logits, decode, top, ch, W)


def clrnet_lanes(sess, img, top, ch):
    """CULane-aspect crop [top, top+ch) plays the 1640x590 CULane frame; CLRNet sees its lower 320/590 (cut 270)."""
    W = img.shape[1]
    c0 = top + int(round(CD.CUT * ch / CD.ORI_H))
    x = cv2.resize(img[c0:top + ch], (800, 320), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0   # BGR, no mean/std
    pred = sess.run(None, {"images": x.transpose(2, 0, 1)[None]})[0][0]
    return [{"pts": np.stack([l[:, 0] * W / CD.ORI_W, top + l[:, 1] * ch / CD.ORI_H], 1)} for l in CD.decode(pred)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--playlist", required=True); ap.add_argument("--images", required=True)
    ap.add_argument("--ufld", required=True); ap.add_argument("--marking", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--crop-top", type=float, default=0.17); ap.add_argument("--crop-bottom", action="store_true")
    ap.add_argument("--detector", choices=["ufld", "clrnet"], default="ufld"); ap.add_argument("--clrnet")
    a = ap.parse_args()
    pl = json.loads(Path(a.playlist).read_text(encoding="utf-8"))
    su = ort.InferenceSession(a.clrnet if a.detector == "clrnet" else a.ufld, providers=["CPUExecutionProvider"])
    sm = ort.InferenceSession(a.marking, providers=["CPUExecutionProvider"])
    res, conf = [], Counter()
    for item in pl["images"]:
        img = B.imread(Path(a.images) / item["image"])
        H, W = img.shape[:2]
        ch = min(H, int(W / (1640.0 / 590.0)))
        top = H - ch if a.crop_bottom else min(max(int(a.crop_top * H), 0), H - ch)
        lanes = clrnet_lanes(su, img, top, ch) if a.detector == "clrnet" else ufld_lanes(su, img, top, ch)
        geo = B.ego_geometry(lanes, W, H)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for side in ("left", "right"):
            gt = item["gt"][side]["type"]
            if geo is None:
                pred, reason = None, "NO_EGO_GEOMETRY"
            else:
                g, yl, xo, *_ = B.strip(gray, hsv, geo[side]["pts"], geo["y_vp"], geo["h"], 800.0 * W / 1280.0)
                if not np.isfinite(xo[1]):
                    pred, reason = None, "NO_STRIP"
                else:
                    x = C.normalise(g, float(xo[1]))[None]
                    p = sm.run(None, {"strips": x})[0][0]
                    c4, _ = F.decide_and_paint(g, yl, "ok", float(xo[1]), C4)
                    if c4.get("multiplicity"):
                        keep = np.array([c[1] == c4["multiplicity"] for c in C.CLASSES]); p = np.where(keep, p, 0.0); p = p / max(p.sum(), 1e-9)
                    j = int(np.argmax(p))
                    pred, reason = (C.CLASSES[j][0], None) if p[j] >= 0.5 else (None, "LOW_CONFIDENCE")
            res.append({"image": item["image"], "side": side, "gt": gt, "pred": pred, "reason": reason})
            conf[(gt, pred)] += 1
    cov = [r for r in res if r["pred"]]
    out = {"schema": "quan-phone-pipeline-pc-v1", "detector": a.detector, "crop": "bottom" if a.crop_bottom else f"top{a.crop_top}", "boundaries": len(res),
           "coverage": len(cov) / len(res), "type_accuracy_on_covered": (sum(r["pred"] == r["gt"] for r in cov) / len(cov)) if cov else None,
           "confusion": {f"{k[0]} -> {k[1]}": v for k, v in conf.most_common()}, "results": res}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("detector", "crop", "boundaries", "coverage", "type_accuracy_on_covered", "confusion")}))


if __name__ == "__main__":
    main()
