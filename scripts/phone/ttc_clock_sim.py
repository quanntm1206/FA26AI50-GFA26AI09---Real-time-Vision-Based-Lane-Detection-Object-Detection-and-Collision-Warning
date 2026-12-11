"""Simulated effect of the 0.1 s frame clock on the TTC filter of the app (EKF-h).

DepthTtcStage.frameIndex rounds the frame time to 1 / ttc.fps (0.1 s) before the filter sees it. KITTI frames are exactly 0.1 s apart, so
the KITTI parity check cannot show this rounding; the app updates the filter at other rates. This script runs the same noisy box heights
through the filter twice, with the true time and with the rounded time, and compares 1/TTC and the true TTC at the first level-1 frame.

Simulation only, not a phone measurement: a car closing at a constant speed from 60 m, box-height noise 1 px (sd), frame-time jitter 10 %.
The filter is a copy of ScaleEkf (height only) in TtcFilters.kt; its constants are read from the app asset depth_ttc_v1.json.

  python scripts/phone/ttc_clock_sim.py [--out docs/reports/app/ttc_clock_sim_v1.json]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "apps/android/app/src/proto/assets/depth_ttc_v1.json"
FY_PX = 2663.16 / 4000 * 1280  # RangeSizePrior.REF_FY scaled to a 1280 px frame
MAX_RANGE_M = 40.0  # TtcGate.MAX_RANGE_M_S1D
START_M, END_M = 60.0, 6.0
RATES_HZ = (6.77, 10.0, 12.17, 14.44)  # detector calls/s and frames/s reported for the A73, plus the KITTI rate
SPEEDS_MPS = (8.0, 12.0)


def load_params(path: Path = ASSET) -> dict:
    j = json.loads(path.read_text(encoding="utf-8"))
    t = j["ttc"]
    return {**t["kf"], "fps": t["fps"], "warn_s": t["warn_s"], "max_ttc_s": t["max_ttc_s"], "min_closing_mps": t["min_closing_mps"],
            "car_h_m": j["priors_m"]["Car"]}


class ScaleEkf:
    """State [l = ln height, r = 1/TTC]; copy of ScaleEkf.step in TtcFilters.kt."""

    def __init__(self, p: dict) -> None:
        self.p = p
        self.t: float | None = None
        self.age = 0

    def _init(self, t: float, m: float) -> None:
        p = self.p
        self.t, self.l, self.r, self.skips, self.age = t, m, 0.0, 0, 1
        self.c = [[p["sigma_l0"] ** 2, 0.0], [0.0, p["sigma_r0"] ** 2]]

    def step(self, t: float, h: float, z_hint: float) -> None:
        p, m = self.p, math.log(h)
        if self.t is None or t - self.t > p["max_gap_s"]:
            return self._init(t, m)
        dt = t - self.t
        rt = min(self.r * dt, p["max_rT"])
        l0, r0 = self.l - math.log(1 - rt), self.r / (1 - rt)
        f01, f11 = dt / (1 - rt), 1 / (1 - rt) ** 2
        q = min(max(p["sigma_a"] / max(z_hint, 1.0), p["sa_min"]), p["sa_max"]) ** 2
        (c00, c01), (c10, c11) = self.c
        a00, a01, a10, a11 = c00 + f01 * c10, c01 + f01 * c11, f11 * c10, f11 * c11
        p00, p01 = a00 + a01 * f01 + q * dt**4 / 4, a01 * f11 + q * dt**3 / 2
        p10, p11 = a10 + a11 * f01 + q * dt**3 / 2, a11 * f11 + q * dt**2
        self.t = t
        nu, s = m - l0, p00 + 2 * p["sigma_e"] ** 2 / (h * h)
        if abs(nu) > math.log(p["max_jump"]):
            return self._init(t, m)
        if nu * nu / s > p["gate_nis"]:
            self.l, self.r, self.c = l0, r0, [[p00, p01], [p10, p11]]
            self.skips += 1
            if self.skips > p["max_skips"]:
                return self._init(t, m)
            self.age += 1
            return None
        k0, k1 = p00 / s, p10 / s
        self.l, self.r = l0 + k0 * nu, r0 + k1 * nu
        self.c = [[p00 - k0 * p00, p01 - k0 * p01], [p10 - k1 * p00, p11 - k1 * p01]]
        self.skips = 0
        self.age += 1
        return None


def rounded_time(t: float, fps: float) -> float:
    """Time the app filter sees: rint(t * fps) / fps (half to even, as Math.rint)."""
    return round(t * fps) / fps


def run(p: dict, hz: float, speed: float, seed: int, rounded: bool) -> tuple[float | None, list[float]]:
    """True TTC (s) at the first level-1 frame (None = never) and the relative errors of 1/TTC while the true TTC is below 4 s."""
    rnd = random.Random(seed)
    ekf = ScaleEkf(p)
    start = t = rnd.random() * 0.1
    onset, errors = None, []
    while (z := START_M - speed * (t - start)) >= END_M:
        h = FY_PX * p["car_h_m"] / z + rnd.gauss(0, 1.0)
        ekf.step(rounded_time(t, p["fps"]) if rounded else t, h, z)
        r, true_ttc = (ekf.r if ekf.age >= p["min_age"] else 0.0), z / speed
        if r * z > p["min_closing_mps"] and z <= MAX_RANGE_M and 1 / r <= p["max_ttc_s"]:
            if true_ttc < 4:
                errors.append(abs(r * true_ttc - 1))
            if onset is None and 1 / r <= p["warn_s"]:
                onset = true_ttc
        t += (1 + rnd.uniform(-0.1, 0.1)) / hz
    return onset, errors


def summary(p: dict, hz: float, speed: float, rounded: bool, seeds: int) -> dict:
    onsets, errors = [], []
    for seed in range(seeds):
        o, e = run(p, hz, speed, seed, rounded)
        errors += e
        if o is not None:
            onsets.append(o)
    errors.sort()
    return {"runs_with_level1": len(onsets), "true_ttc_at_level1_mean_s": round(st.mean(onsets), 3),
            "true_ttc_at_level1_sd_s": round(st.pstdev(onsets), 3), "rel_err_median": round(st.median(errors), 4),
            "rel_err_p90": round(errors[int(0.9 * len(errors))], 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "docs/reports/app/ttc_clock_sim_v1.json")
    ap.add_argument("--seeds", type=int, default=400)
    a = ap.parse_args()
    p = load_params()
    rows = []
    for hz in RATES_HZ:
        for v in SPEEDS_MPS:
            row = {"rate_hz": hz, "closing_mps": v, "true_time": summary(p, hz, v, False, a.seeds),
                   "rounded_time": summary(p, hz, v, True, a.seeds)}
            rows.append(row)
            x, y = row["true_time"], row["rounded_time"]
            print(f"{hz:5.2f} Hz {v:4.0f} m/s  median error {x['rel_err_median']:.4f} -> {y['rel_err_median']:.4f}  "
                  f"TTC at level 1 {x['true_ttc_at_level1_mean_s']:.3f} -> {y['true_ttc_at_level1_mean_s']:.3f} s")
    doc = {"schema": "ttc-clock-sim-v1", "kind": "simulation, not a phone measurement", "script": "scripts/phone/ttc_clock_sim.py",
           "seeds": a.seeds, "box_height_noise_px": 1.0, "frame_time_jitter": 0.1, "error": "abs(estimated 1/TTC * true TTC - 1), true TTC < 4 s",
           "rows": rows}
    a.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
