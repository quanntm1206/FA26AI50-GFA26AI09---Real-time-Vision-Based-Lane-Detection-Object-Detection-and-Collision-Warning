"""Curvature split of CULane for the curved-lane track (docs/reports/lane/lane_curve_protocol_v1.json, step C0).

Per lane (CULane GT .lines.txt, 1640x590): points with y >= CUT (the part the 800x320 crop sees), deviation = max
perpendicular distance of a point from the chord between the lowest and the highest point (px). A straight lane gives 0
whatever its slant. Image score = max over its lanes (lanes with < 3 points ignored).
Threshold = the given quantile of the TRAIN image scores (never VAL/test); VAL images at/above it -> val_curve.txt.

  python scripts/lane/culane_curve_subset.py --culane "E:/Đồ án/data/canonical/CULane" --out D:/FA26AI71_lane_curve/c0
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

CUT = 270.0


def parse_lines(text: str) -> list[list[tuple[float, float]]]:
    lanes = []
    for row in text.splitlines():
        v = [float(t) for t in row.split()]
        pts = [(v[i], v[i + 1]) for i in range(0, len(v) - 1, 2)]
        if pts:
            lanes.append(pts)
    return lanes


def lane_deviation(pts: list[tuple[float, float]]) -> float | None:
    p = [q for q in pts if q[1] >= CUT]
    if len(p) < 3:
        return None
    p.sort(key=lambda q: -q[1])  # bottom -> top
    (x0, y0), (x1, y1) = p[0], p[-1]
    n = math.hypot(x1 - x0, y1 - y0)
    if n == 0:
        return None
    return max(abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0)) / n for x, y in p)


def image_score(text: str) -> float:
    devs = [d for d in (lane_deviation(ln) for ln in parse_lines(text)) if d is not None]
    return max(devs) if devs else 0.0


def scores(culane: Path, list_file: Path, gt_from_line) -> dict[str, float]:
    out = {}
    for line in list_file.read_text().splitlines():
        if not line.strip():
            continue
        img = gt_from_line(line)
        gt = culane / (img.lstrip("/")[:-4] + ".lines.txt")
        out[img] = image_score(gt.read_text()) if gt.exists() else 0.0
    return out


def quantile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--culane", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quantile", type=float, default=0.90)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tr = scores(a.culane, a.culane / "list/train_gt.txt", lambda l: l.split()[0])
    thr = quantile(list(tr.values()), a.quantile)
    va = scores(a.culane, a.culane / "list/val.txt", lambda l: l.strip())
    curve = [k for k, v in va.items() if v >= thr]
    straight = [k for k, v in va.items() if v < thr]
    (a.out / "val_curve.txt").write_text("\n".join(curve) + "\n")
    (a.out / "val_straight.txt").write_text("\n".join(straight) + "\n")
    (a.out / "train_curve_scores.json").write_text(json.dumps(tr))
    rep = {"quantile": a.quantile, "threshold_px": thr, "train_images": len(tr), "val_images": len(va),
           "val_curve": len(curve), "val_straight": len(straight), "val_curve_frac": len(curve) / len(va),
           "train_frac_at_or_above": sum(v >= thr for v in tr.values()) / len(tr)}
    (a.out / "c0_split.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
