"""amendment_13 D1H: hybrid lanes = near rows of the deployed student + far rows of D1, merged per frame of two raw jsons.

Rule (registered before any result, CULane 1640x590 px of the app crop, mapped to bitmap px through the crop):
lanes of the two models are paired by bottom x (linear fit of the 6 lowest points, extrapolated to y 590) nearest first, |dx| <= 60;
for a pair, rows y >= 430 come from the deployed student (D1's row where the student lacks it) and rows y < 430 from D1 (the student's
row where D1 lacks it); when both lanes span y 430 and differ by > 20 px there, the student's lane is used whole; unpaired lanes stay.
Rows of both students are the same 72 anchors, so a row is matched by its y (rounded to 0.5 bitmap px).

The output raw json holds decoded points only (no logits), which lane_replay.py simulate --variant v2 reads as the model lanes.

  python scripts/phone/lane_hybrid_merge.py --near D:/FA26AI71_d4/out/amend11/raw_c20_s7.json \
      --far D:/FA26AI71_d4/out/amend12/raw_c20_s7_d1.json --out D:/FA26AI71_d4/out/amend13/raw_c20_s7_d1h.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_g3_frame import app_crop, parse_lanes  # noqa: E402

ORI_W, ORI_H = 1640.0, 590.0
SPLIT_Y = 430.0     # CULane px
PAIR_DX = 60.0
KINK_DX = 20.0


def _bottom_x(lane: np.ndarray, y_bot: float) -> float:
    p = lane[np.argsort(-lane[:, 1])][:6]
    if len(p) < 2 or np.ptp(p[:, 1]) < 1e-6:
        return float(p[0, 0])
    k, b = np.polyfit(p[:, 1], p[:, 0], 1)
    return float(k * y_bot + b)


def _x_at(lane: np.ndarray, y: float) -> float | None:
    o = np.argsort(lane[:, 1])
    ys, xs = lane[o, 1], lane[o, 0]
    if y < ys[0] or y > ys[-1]:
        return None
    return float(np.interp(y, ys, xs))


def _key(y: float) -> float:
    return round(float(y) * 2) / 2


def merge_lanes(near: list[np.ndarray], far: list[np.ndarray], w: int, h: int, crop_top_frac: float) -> list[np.ndarray]:
    """Bitmap-px lanes (each (N, 2)) of the deployed student (`near`) and D1 (`far`) -> merged lanes, each sorted by y descending."""
    top, ch = app_crop(int(w), int(h), crop_top_frac)
    sy, sx = ch / ORI_H, w / ORI_W
    y_bot, y_split = top + ch, top + SPLIT_Y * sy
    near = [l for l in near if len(l) >= 2]
    far = [l for l in far if len(l) >= 2]
    bn = [_bottom_x(l, y_bot) for l in near]
    bf = [_bottom_x(l, y_bot) for l in far]
    cand = sorted((abs(a - b), i, j) for i, a in enumerate(bn) for j, b in enumerate(bf) if abs(a - b) <= PAIR_DX * sx)
    used_n, used_f, out = set(), set(), []
    for _, i, j in cand:
        if i in used_n or j in used_f:
            continue
        used_n.add(i); used_f.add(j)
        a, b = near[i], far[j]
        xa, xb = _x_at(a, y_split), _x_at(b, y_split)
        if xa is not None and xb is not None and abs(xa - xb) > KINK_DX * sx:
            out.append(a)
            continue
        pa = {_key(y): (x, y) for x, y in a}
        pb = {_key(y): (x, y) for x, y in b}
        pts = []
        for k in set(pa) | set(pb):
            first, second = (pa, pb) if k >= _key(y_split) else (pb, pa)
            pts.append(first[k] if k in first else second[k])
        m = np.array(pts, dtype=float)
        out.append(m[np.argsort(-m[:, 1], kind="stable")])
    out += [near[i] for i in range(len(near)) if i not in used_n]
    out += [far[j] for j in range(len(far)) if j not in used_f]
    return out


def encode(lanes) -> str:
    return "|".join(";".join(f"{x:.2f}:{y:.2f}" for x, y in ln) for ln in lanes)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--near", type=Path, required=True, help="raw json of the deployed student")
    ap.add_argument("--far", type=Path, required=True, help="raw json of D1")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rn = json.loads(a.near.read_text(encoding="utf-8"))
    rf = json.loads(a.far.read_text(encoding="utf-8"))
    pn, pf = rn["params"], rf["params"]
    if pn["run"] != pf["run"] or pn["crop_top_frac"] != pf["crop_top_frac"]:
        raise SystemExit("near / far raw jsons are not of the same run / crop")
    ctf = float(pn["crop_top_frac"])
    items, n_both = {}, 0
    for k, it in rn["items"].items():
        jf = rf["items"].get(k)
        if jf is None:
            continue
        n_both += 1
        lanes = merge_lanes(parse_lanes(it["lanes"]), parse_lanes(jf["lanes"]), it["img_w"], it["img_h"], ctf)
        items[k] = {"img_w": it["img_w"], "img_h": it["img_h"], "lanes": encode(lanes)}
    params = {"run": pn["run"], "clip": pn.get("clip"), "crop_top_frac": ctf, "hybrid": "amendment_13 D1H",
              "near_onnx_sha256": pn.get("onnx_sha256"), "far_onnx_sha256": pf.get("onnx_sha256"),
              "split_y_culane": SPLIT_Y, "pair_dx": PAIR_DX, "kink_dx": KINK_DX, "logits_run": False, "frames_done": n_both}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"params": params, "items": items}), encoding="utf-8")
    print(json.dumps({"items": n_both, "out": str(a.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
