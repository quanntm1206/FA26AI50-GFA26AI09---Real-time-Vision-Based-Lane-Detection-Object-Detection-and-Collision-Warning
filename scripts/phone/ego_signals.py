"""amendment 38: ego speed / longitudinal acceleration per frame (KITTI OXTS + A73 LaneTeach segments).

KITTI: one OXTS line per frame, field 8 = vf (forward velocity, m/s), field 14 = af (forward acceleration, m/s^2).
A73: speed = GPS speed interpolated on video_ms. The phone mount is unknown, so the longitudinal axis is fitted: gravity is removed from
the accelerometer with a 60 s centered (amendment 38b) moving mean per axis, the result is low-passed with a 1.0 s centered moving mean, resampled to
the 1 Hz GPS times and u is the least-squares 3-vector of dv/dt_gps ~= a_dyn . u (no intercept). If the Pearson r of the fit is < 0.6
the along signal falls back to the GPS speed derivative (along_src = "gps"), otherwise "imu".

  python scripts/phone/ego_signals.py kitti --oxts-dir DIR --seqs 0000,0001 --out OUTDIR
  python scripts/phone/ego_signals.py a73 --seg DIR [--seg DIR ...] --out OUTDIR
  python scripts/phone/ego_signals.py comma --seg DIR --name c051 [--seg DIR --name cNNN ...] --out OUTDIR   (or --index FILE)

comma2k19 (amendment 42): speed from processed_log/CAN/speed/{t,value}, t relative to global_pose/frame_times[0]; sorted, samples with
dt <= 1e-4 s dropped, interpolated on a 0.1 s grid, 0.5 s moving mean, along = gradient, along_src = "can".
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

R_MIN = 0.6
GRAVITY_WIN_S = 60.0   # amendment 38b: 2 s removed the braking itself (r ~0.1); 60 s gives r 0.91 on 090054
LOWPASS_WIN_S = 1.0    # amendment 38b
MIN_GPS_ROWS = 10


def kitti_ego(oxts_txt: Path, fps: float = 10.0) -> pd.DataFrame:
    rows = []
    lines = [ln for ln in Path(oxts_txt).read_text().splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        parts = ln.split()
        if len(parts) < 15:
            raise ValueError(f"{oxts_txt}: line {i} has {len(parts)} fields, need >= 15")
        rows.append((i, int(round(i * 1000 / fps)), float(parts[8]), float(parts[14])))
    return pd.DataFrame(rows, columns=["frame", "video_ms", "speed_mps", "along_mps2"])


def _centered_mean(t: np.ndarray, x: np.ndarray, win_s: float) -> np.ndarray:
    """Mean of x over [t - win/2, t + win/2] for (possibly non-uniform) sorted times t (seconds); x is (n, k)."""
    cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    lo = np.searchsorted(t, t - win_s / 2, side="left")
    hi = np.searchsorted(t, t + win_s / 2, side="right")
    return (cs[hi] - cs[lo]) / (hi - lo)[:, None]


def _read_gps(seg_dir: Path) -> pd.DataFrame:
    gps = pd.read_csv(Path(seg_dir) / "gps.csv")
    gps = gps.dropna(subset=["elapsed_ns", "video_ms", "speed_mps"]).sort_values("video_ms")
    if len(gps) < MIN_GPS_ROWS:
        raise ValueError(f"{seg_dir}: only {len(gps)} gps rows, need >= {MIN_GPS_ROWS}")
    return gps.reset_index(drop=True)


def _gps_deriv(gps: pd.DataFrame) -> np.ndarray:
    return np.gradient(gps.speed_mps.to_numpy(float), gps.video_ms.to_numpy(float) / 1000.0)


def _imu_lowpassed(seg_dir: Path, gps: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (video_ms of accel rows, low-passed gravity-free accel (n, 3))."""
    imu = pd.read_csv(Path(seg_dir) / "imu.csv")
    acc = imu[imu.sensor == "accel"].sort_values("elapsed_ns")
    if len(acc) < 2:
        raise ValueError(f"{seg_dir}: fewer than 2 accel rows")
    slope, icpt = np.polyfit(gps.elapsed_ns.to_numpy(float), gps.video_ms.to_numpy(float), 1)
    t_ms = slope * acc.elapsed_ns.to_numpy(float) + icpt
    t = t_ms / 1000.0
    a = acc[["x", "y", "z"]].to_numpy(float)
    a_dyn = a - _centered_mean(t, a, GRAVITY_WIN_S)
    return t_ms, _centered_mean(t, a_dyn, LOWPASS_WIN_S)


def _fit_axis(seg_dir: Path, gps: pd.DataFrame) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    t_ms, a_lp = _imu_lowpassed(seg_dir, gps)
    tg = gps.video_ms.to_numpy(float)
    a_g = np.column_stack([np.interp(tg, t_ms, a_lp[:, k]) for k in range(3)])
    dv = _gps_deriv(gps)
    ok = (tg >= t_ms[0]) & (tg <= t_ms[-1]) & np.isfinite(dv)
    if ok.sum() < 3:
        raise ValueError(f"{seg_dir}: gps and imu time ranges barely overlap")
    u = np.linalg.lstsq(a_g[ok], dv[ok], rcond=None)[0]
    pred = a_g[ok] @ u
    r = float(np.corrcoef(pred, dv[ok])[0, 1]) if pred.std() > 0 and dv[ok].std() > 0 else 0.0
    return u, r, t_ms, a_lp


def a73_axis(seg_dir: Path) -> tuple[np.ndarray, float]:
    u, r, _, _ = _fit_axis(seg_dir, _read_gps(seg_dir))
    return u, r


def a73_ego(seg_dir: Path) -> pd.DataFrame:
    seg_dir = Path(seg_dir)
    gps = _read_gps(seg_dir)
    last = float(pd.read_csv(seg_dir / "frames.csv").video_ms.max())
    grid = np.arange(0, int(last) + 1, 100, dtype=float)
    tg = gps.video_ms.to_numpy(float)
    speed = np.interp(grid, tg, gps.speed_mps.to_numpy(float))
    u, r, t_ms, a_lp = _fit_axis(seg_dir, gps)
    if r < R_MIN:
        along, src = np.interp(grid, tg, _gps_deriv(gps)), "gps"
    else:
        along, src = np.interp(grid, t_ms, a_lp @ u), "imu"
    return pd.DataFrame({"video_ms": grid.astype(int), "speed_mps": speed, "along_mps2": along, "along_src": src})


COMMA_SMOOTH_S = 0.5
COMMA_MIN_DT = 1e-4


def comma_signal(t: np.ndarray, speed: np.ndarray, t_end: float) -> pd.DataFrame:
    """CAN speed samples (t seconds relative to the first video frame) -> 10 Hz ego frame from 0 to t_end."""
    t, speed = np.asarray(t, float).ravel(), np.asarray(speed, float).ravel()
    ok = np.isfinite(t) & np.isfinite(speed)
    t, speed = t[ok], speed[ok]
    order = np.argsort(t, kind="stable")
    t, speed = t[order], speed[order]
    keep = np.concatenate([[True], np.diff(t) > COMMA_MIN_DT]) if len(t) else np.zeros(0, bool)
    t, speed = t[keep], speed[keep]
    if len(t) < 2:
        raise ValueError(f"need >= 2 usable CAN speed samples, got {len(t)}")
    grid_ms = np.arange(0, int(round(t_end * 1000)) + 1, 100)
    grid = grid_ms / 1000.0
    sp = _centered_mean(grid, np.interp(grid, t, speed)[:, None], COMMA_SMOOTH_S)[:, 0]
    along = np.gradient(sp, grid) if len(grid) > 1 else np.zeros(len(grid))
    return pd.DataFrame({"video_ms": grid_ms, "speed_mps": sp, "along_mps2": along, "along_src": "can"})


def comma_ego(seg_dir: Path) -> pd.DataFrame:
    seg_dir = Path(seg_dir)
    ft = np.load(seg_dir / "global_pose" / "frame_times", allow_pickle=False).ravel().astype(float)
    can = seg_dir / "processed_log" / "CAN" / "speed"
    t = np.load(can / "t", allow_pickle=False).ravel().astype(float) - ft[0]
    value = np.load(can / "value", allow_pickle=False).ravel().astype(float)
    return comma_signal(t, value, float(ft[-1] - ft[0]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kitti")
    k.add_argument("--oxts-dir", type=Path, required=True)
    k.add_argument("--seqs", required=True, help="comma separated, e.g. 0000,0001")
    k.add_argument("--out", type=Path, required=True)
    k.add_argument("--fps", type=float, default=10.0)
    a = sub.add_parser("a73")
    a.add_argument("--seg", type=Path, action="append", required=True)
    a.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("comma")
    c.add_argument("--seg", type=Path, action="append", default=[], help="comma2k19 segment dir (repeat, pair with --name)")
    c.add_argument("--name", action="append", default=[], help="name per --seg, e.g. c051")
    c.add_argument("--index", type=Path, default=None, help="file with lines '<name> <segdir>', e.g. 'c001 /data/seg'")
    c.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "comma":
        pairs = list(zip(args.name, args.seg))
        if len(args.name) != len(args.seg):
            ap.error("--seg and --name must be given the same number of times")
        if args.index is not None:
            for ln in args.index.read_text(encoding="utf-8").splitlines():
                if ln.strip() and not ln.lstrip().startswith("#"):
                    name, _, seg = ln.strip().partition(" ")
                    pairs.append((name, Path(seg.strip())))
        if not pairs:
            ap.error("comma needs --seg/--name pairs or --index")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "comma":
        for name, seg in pairs:
            comma_ego(seg).to_csv(args.out / f"comma_{name}.csv", index=False)
    elif args.cmd == "kitti":
        for seq in [s.strip() for s in args.seqs.split(",") if s.strip()]:
            kitti_ego(args.oxts_dir / f"{seq}.txt", args.fps).to_csv(args.out / f"kitti_{seq}.csv", index=False)
    else:
        for seg in args.seg:
            df = a73_ego(seg)
            u, r = a73_axis(seg)
            df.to_csv(args.out / f"a73_{seg.name}.csv", index=False)
            print(f"{seg.name} r={r:.3f} src={df.along_src.iloc[0]} u={np.round(u, 4).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
