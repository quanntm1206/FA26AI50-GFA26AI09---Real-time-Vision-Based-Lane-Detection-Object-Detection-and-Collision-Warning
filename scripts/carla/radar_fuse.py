"""Fuse CARLA radar points into camera tracks.csv rows (amendment 53 step 5).

For each tracks.csv row, the radar tick at its video_ms contributes the points whose azimuth lies in the box
horizontal span (az = atan((u - cx) / fx), u = x1, x2) and whose altitude lies in the box vertical span. Of those,
the nearest-depth cluster (points within CLUSTER_M of the minimum depth, at least MIN_POINTS) gives:
  radar_range_m = median depth, radar_vr_mps = median velocity (< 0 = approaching), radar_lat_m = median depth * sin(az)
(NaN when there is no cluster; az > 0 is to the right, as the image u axis). Fused runs get
range_m := radar_range_m and v2m_m := radar_range_m where present (camera values kept elsewhere; the camera range
is kept in cam_range_m).

Altitude of a pixel row v: alt = -pitch_down - atan((v - cy) / fy). The radar is mounted level, the camera pitched down.
Not modelled: the 1.5 m longitudinal and 0.5 m vertical offset between the two sensors.

Usage: python radar_fuse.py --runs <cam_in> --radar-dir <cap>/radar --camera <cap>/camera.json --out <fused_in>
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CLUSTER_M = 3.0
MIN_POINTS = 2
TICK_TOL_MS = 60.0
RADAR_COLS = ["radar_range_m", "radar_vr_mps", "radar_lat_m"]


def box_spans(x1, y1, x2, y2, cam: dict) -> tuple[float, float, float, float]:
    """(az_lo, az_hi, alt_lo, alt_hi) in rad of a box. cam: fx, fy, cx, cy, pitch_down_deg."""
    fx, fy, cx, cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]
    pd_rad = math.radians(cam.get("pitch_down_deg", 0.0))
    az1, az2 = math.atan((x1 - cx) / fx), math.atan((x2 - cx) / fx)
    alt_top = -pd_rad - math.atan((y1 - cy) / fy)
    alt_bot = -pd_rad - math.atan((y2 - cy) / fy)
    return min(az1, az2), max(az1, az2), min(alt_top, alt_bot), max(alt_top, alt_bot)


def fuse_box(points, box, cam: dict) -> tuple[float, float, float]:
    """(radar_range_m, radar_vr_mps, radar_lat_m) for one box; NaN triple when no cluster."""
    nan = (math.nan, math.nan, math.nan)
    p = np.asarray(points, float).reshape(-1, 4)
    if not len(box) == 4 or not len(p):
        return nan
    az_lo, az_hi, alt_lo, alt_hi = box_spans(*box, cam)
    m = (p[:, 2] >= az_lo) & (p[:, 2] <= az_hi) & (p[:, 3] >= alt_lo) & (p[:, 3] <= alt_hi)
    q = p[m]
    if not len(q):
        return nan
    q = q[q[:, 1] <= q[:, 1].min() + CLUSTER_M]
    if len(q) < MIN_POINTS:
        return nan
    depth = float(np.median(q[:, 1]))
    return depth, float(np.median(q[:, 0])), float(np.median(q[:, 1] * np.sin(q[:, 2])))


def load_radar(path: Path) -> tuple[np.ndarray, list]:
    """(tick times in ms ascending, list of point arrays) from a radar/<ep>.jsonl."""
    t, pts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                t.append(float(d["t_s"]) * 1000.0)
                pts.append(np.asarray(d["points"], float).reshape(-1, 4))
    order = np.argsort(t, kind="stable")
    return np.asarray(t, float)[order], [pts[i] for i in order]


def fuse_tracks(tr: pd.DataFrame, radar_t: np.ndarray, radar_pts: list, cam: dict) -> pd.DataFrame:
    """Copy of tr with radar columns and fused range_m / v2m_m."""
    out = tr.copy()
    n = len(out)
    res = np.full((n, 3), np.nan)
    vm = pd.to_numeric(out["video_ms"], errors="coerce").to_numpy(float)
    box = out[["x1", "y1", "x2", "y2"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if len(radar_t):
        j = np.clip(np.searchsorted(radar_t, vm), 1, max(len(radar_t) - 1, 1))
        lo, hi = np.maximum(j - 1, 0), np.minimum(j, len(radar_t) - 1)
        idx = np.where(np.abs(radar_t[lo] - vm) <= np.abs(radar_t[hi] - vm), lo, hi)
        for i in range(n):
            if np.isfinite(vm[i]) and np.all(np.isfinite(box[i])) and abs(radar_t[idx[i]] - vm[i]) <= TICK_TOL_MS:
                res[i] = fuse_box(radar_pts[idx[i]], box[i], cam)
    for k, c in enumerate(RADAR_COLS):
        out[c] = res[:, k]
    cam_range = pd.to_numeric(out["range_m"], errors="coerce")
    out["cam_range_m"] = cam_range
    have = np.isfinite(res[:, 0])
    out["range_m"] = np.where(have, res[:, 0], cam_range)
    out["v2m_m"] = np.where(have, res[:, 0], cam_range)
    return out


def cam_from_profile(path: Path) -> dict:
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"fx": float(c["fx"]), "fy": float(c["fy"]), "cx": float(c["cx"]), "cy": float(c["cy"]),
            "pitch_down_deg": -float(c.get("camera_pitch_deg", 0.0))}


def run_episode(run: Path) -> str:
    """Episode name of a run folder: stem of the video in headless.json, else the folder name after its prefix."""
    h = run / "headless.json"
    if h.is_file():
        v = json.loads(h.read_text(encoding="utf-8")).get("video", "")
        if v:
            return Path(v).stem
    return run.name.split("_", 1)[1] if "_" in run.name else run.name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True, help="folder of camera run folders (tracks.csv, headless.json, run.json)")
    ap.add_argument("--radar-dir", type=Path, required=True)
    ap.add_argument("--camera", type=Path, required=True, help="capture camera.json")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    cam = cam_from_profile(a.camera)
    a.out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for run in sorted(p for p in a.runs.iterdir() if (p / "tracks.csv").is_file()):
        ep = run_episode(run)
        rp = a.radar_dir / f"{ep}.jsonl"
        if not rp.is_file():
            print(f"radar file missing for {run.name}: {rp}", file=sys.stderr)
            return 2
        rt, rpts = load_radar(rp)
        tr = pd.read_csv(run / "tracks.csv")
        fused = fuse_tracks(tr, rt, rpts, cam)
        d = a.out / run.name
        d.mkdir(parents=True, exist_ok=True)
        fused.to_csv(d / "tracks.csv", index=False)
        for f in ("headless.json", "run.json"):
            if (run / f).is_file():
                shutil.copy(run / f, d / f)
        stats[run.name] = {"rows": int(len(fused)), "radar_rows": int(fused["radar_range_m"].notna().sum())}
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
