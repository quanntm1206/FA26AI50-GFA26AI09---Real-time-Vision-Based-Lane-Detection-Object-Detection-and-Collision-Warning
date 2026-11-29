"""amendment 78 (S20y): ego yaw rate from the phone gyro of the raw A73 recordings, mapped to video_ms; control C3 picks the axis.

Gyro rows of imu.csv (elapsed_ns, sensor=gyro, x, y, z rad/s) -> video_ms through frames.csv (elapsed_ns -> video_ms, linear interpolation);
per 100 ms video bin the mean of each axis. C3: over all segments, the axis whose rate correlates best with the GPS bearing rate (speed > 5
m/s, |bearing rate| < 30 deg/s, bearing differences unwrapped) is the yaw axis, |r| >= 0.7 required, sign = sign of r. Output: a copy of each
ego csv (E:/week_runs/ego/a73_<id>.csv) with a yaw_dps column (nearest 100 ms bin), so warn_rules_replay.attach_ego can read it.

  python scripts/ext78/ego_yaw.py --raw E:/A73_raw/drive_20261004/raw/Documents/LaneTeach --ego E:/week_runs/ego --out E:/week_runs/a78/ego
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEGS = ["20261004_082052", "20261004_084053", "20261004_092055", "20261004_102057", "20261004_105903", "20261004_111903",
        "20261004_113904", "20261004_120654", "20261004_124656", "20261004_130656", "20261004_132657"]
BIN_MS = 100.0
R_MIN = 0.7


def gyro_bins(seg_dir: Path) -> pd.DataFrame:
    imu = pd.read_csv(seg_dir / "imu.csv")
    g = imu[imu["sensor"] == "gyro"]
    fr = pd.read_csv(seg_dir / "frames.csv").dropna(subset=["elapsed_ns", "video_ms"]).sort_values("elapsed_ns")
    vm = np.interp(g["elapsed_ns"].to_numpy(float), fr["elapsed_ns"].to_numpy(float), fr["video_ms"].to_numpy(float))
    ok = (g["elapsed_ns"].to_numpy(float) >= fr["elapsed_ns"].iloc[0]) & (g["elapsed_ns"].to_numpy(float) <= fr["elapsed_ns"].iloc[-1])
    d = pd.DataFrame({"bin": np.floor(vm[ok] / BIN_MS) * BIN_MS, "x": g["x"].to_numpy(float)[ok], "y": g["y"].to_numpy(float)[ok],
                      "z": g["z"].to_numpy(float)[ok]})
    return d.groupby("bin", as_index=False).mean().rename(columns={"bin": "video_ms"})


def bearing_rate(seg_dir: Path) -> pd.DataFrame:
    gp = pd.read_csv(seg_dir / "gps.csv").dropna(subset=["video_ms", "bearing_deg", "speed_mps"]).sort_values("video_ms")
    t = gp["video_ms"].to_numpy(float) / 1000.0
    b = np.unwrap(np.radians(gp["bearing_deg"].to_numpy(float)))
    rate = np.degrees(np.gradient(b, t))
    return pd.DataFrame({"video_ms": gp["video_ms"].to_numpy(float), "brate": rate, "speed": gp["speed_mps"].to_numpy(float)})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--ego", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    bins, pairs = {}, []
    for s in SEGS:
        gb = gyro_bins(a.raw / s)
        bins[s] = gb
        br = bearing_rate(a.raw / s)
        br = br[(br["speed"] > 5) & (br["brate"].abs() < 30)]
        j = np.clip(np.searchsorted(gb["video_ms"].to_numpy(), br["video_ms"].to_numpy()), 0, len(gb) - 1)
        pairs.append(pd.DataFrame({"brate": br["brate"].to_numpy(), **{c: np.degrees(gb[c].to_numpy()[j]) for c in "xyz"}}))
    p = pd.concat(pairs, ignore_index=True)
    r = {c: float(np.corrcoef(p["brate"], p[c])[0, 1]) for c in "xyz"}
    axis = max(r, key=lambda c: abs(r[c]))
    c3 = {"r": r, "axis": axis, "sign": 1 if r[axis] > 0 else -1, "n_pairs": int(len(p)), "pass": abs(r[axis]) >= R_MIN}
    print("C3", json.dumps(c3))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "control_c3.json").write_text(json.dumps(c3, indent=1), encoding="utf-8")
    if not c3["pass"]:
        print("C3 FAIL -> S20y stops")
        return 1
    for s in SEGS:
        ego = pd.read_csv(a.ego / f"a73_{s}.csv")
        gb = bins[s]
        j = np.clip(np.searchsorted(gb["video_ms"].to_numpy(), pd.to_numeric(ego["video_ms"], errors="coerce").to_numpy(float) - BIN_MS / 2),
                    0, len(gb) - 1)
        ego["yaw_dps"] = c3["sign"] * np.degrees(gb[axis].to_numpy()[j])
        ego.to_csv(a.out / f"a73_{s}.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
