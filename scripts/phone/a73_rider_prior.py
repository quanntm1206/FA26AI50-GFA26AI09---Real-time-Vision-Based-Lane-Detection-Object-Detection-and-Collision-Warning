"""amendment 73: rider height prior from KITTI Tracking (real data) - app_fps_protocol_v1 amendment_73.calibration.

Detections of class rider in the phone default KITTI runs are matched to KITTI Cyclist labels of the same frame (detection centre inside the
label box and IoU >= 0.3, truncation 0, occlusion <= 1); Z_near = min camera z of the 3D box corners; 5 <= Z_near <= 40 m;
H_rider = median(Z_near * h_px / fy), fy 721.5377. Cross-check on the CARLA 65 capture (Z = gt_gap_m) with --carla.

  python scripts/phone/a73_rider_prior.py --runs E:/adastest_data/runs/amend16_kitti/G1def_/B \
      --labels "E:/Đồ án/data/canonical/KITTI/Tracking/training/label_02" --out E:/week_runs/a73/rider_prior.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

FY_KITTI = 721.5377
CYCLIST_PRIOR = 1.7609398183829443
Z_RANGE = (5.0, 40.0)
IOU_MIN = 0.3


def z_near(h: float, w: float, l: float, x: float, z: float, ry: float) -> float:
    """Min camera z over the 4 ground corners of a KITTI 3D box (location = bottom centre, ry = yaw about the camera y axis)."""
    c, s = math.cos(ry), math.sin(ry)
    zs = []
    for dx, dz in ((l / 2, w / 2), (l / 2, -w / 2), (-l / 2, w / 2), (-l / 2, -w / 2)):
        zs.append(z + (-s * dx + c * dz))
    return min(zs)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def load_cyclists(path: Path) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for line in open(path, encoding="utf-8"):
        p = line.split()
        if len(p) < 17 or p[2] != "Cyclist":
            continue
        trunc, occ = float(p[3]), int(p[4])
        if trunc > 0 or occ > 1:
            continue
        box = [float(v) for v in p[6:10]]
        h, w, l, x, y, z, ry = (float(v) for v in p[10:17])
        out.setdefault(int(p[0]), []).append({"box": box, "z_near": z_near(h, w, l, x, z, ry)})
    return out


def match(tracks: pd.DataFrame, cyc: dict[int, list[dict]], fy: float = FY_KITTI) -> list[dict]:
    recs = []
    for r in tracks[tracks.cls == "rider"].itertuples():
        f = int(round(r.video_ms / 100.0))
        det = [r.x1, r.y1, r.x2, r.y2]
        cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
        best = None
        for g in cyc.get(f, []):
            b = g["box"]
            if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
                v = iou(det, b)
                if v >= IOU_MIN and (best is None or v > best[0]):
                    best = (v, g)
        if best and Z_RANGE[0] <= best[1]["z_near"] <= Z_RANGE[1]:
            hpx = r.y2 - r.y1
            recs.append({"frame": f, "z": best[1]["z_near"], "h_px": hpx, "H": best[1]["z_near"] * hpx / fy,
                         "v2m_rel_err_old": (fy * CYCLIST_PRIOR / hpx - best[1]["z_near"]) / best[1]["z_near"]})
    return recs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    recs = []
    for run in sorted(a.runs.iterdir()):
        m = re.search(r"_(\d{4})$", run.name)
        if not m or not (run / "tracks.csv").is_file() or not (a.labels / f"{m.group(1)}.txt").is_file():
            continue
        cyc = load_cyclists(a.labels / f"{m.group(1)}.txt")
        if not cyc:
            continue
        tr = pd.read_csv(run / "tracks.csv", usecols=["video_ms", "cls", "x1", "y1", "x2", "y2"])
        for x in match(tr, cyc):
            recs.append({"seq": m.group(1), **x})
    df = pd.DataFrame(recs)
    H = float(df.H.median())
    rng = np.random.default_rng(73)
    seqs = df.seq.unique()
    boots = []
    for _ in range(2000):   # resample sequences (clustered bootstrap)
        pick = rng.choice(seqs, size=len(seqs), replace=True)
        boots.append(float(pd.concat([df[df.seq == s] for s in pick]).H.median()))
    res = {"n_matches": int(len(df)), "sequences": sorted(seqs.tolist()), "per_seq_n": df.seq.value_counts().to_dict(),
           "H_rider_m": H, "H_rider_ci95_seq_bootstrap": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
           "old_prior_m": CYCLIST_PRIOR, "old_v2m_median_signed_rel_err": float(df.v2m_rel_err_old.median()),
           "z_median_m": float(df.z.median())}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
