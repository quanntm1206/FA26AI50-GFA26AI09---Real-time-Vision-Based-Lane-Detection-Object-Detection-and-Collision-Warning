"""prototype_v2_alerts: golden sequences for the Kotlin TailgateTier parity test (headway_tier.tier_on with the amendment 70 parameters).

Synthetic lead series (seed 70): runs of close following at 40-70 km/h with dropouts, speed dips below 30 km/h, NaN range and frame gaps
> 0.3 s, so every branch of tier_on is exercised.

  python scripts/phone/tailgate_golden.py --out apps/android/app/src/testProto/resources/tailgate_golden.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import headway_tier as ht
import a70_tailgate as a70


def series(seed: int, n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t, rows = 0.0, []
    while len(rows) < n:                                      # regimes of 0.5-4 s with constant speed / headway, plus dropouts
        v = float(rng.choice([6.0, 9.0, 12.0, 16.0, 20.0]))
        h = float(rng.choice([0.5, 0.7, 0.79, 0.8, 0.81, 1.0, 1.5]))
        end = t + float(rng.uniform(0.5, 4.0))
        while t < end and len(rows) < n:
            t += 0.4 if rng.random() < 0.02 else float(rng.choice([0.066, 0.1]))
            r = float("nan") if rng.random() < 0.03 else v * h * float(rng.uniform(0.98, 1.02))
            v_out = float("nan") if rng.random() < 0.02 else v
            rows.append((round(t, 3), r, v_out))
    return pd.DataFrame(rows, columns=["t_s", "range_m", "v_ego"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cases = []
    for seed in (70, 71, 72):
        s = series(seed)
        on, onsets = ht.tier_on(s, a70.H)
        cases.append({"seed": seed, "t": s.t_s.tolist(), "range": [None if np.isnan(x) else x for x in s.range_m],
                      "v": [None if np.isnan(x) else x for x in s.v_ego], "on": [bool(x) for x in on], "onsets": onsets})
    a.out.write_text(json.dumps({"h": a70.H, "hold_s": ht.HOLD_S, "v_min": ht.V_MIN_MPS, "cases": cases}), encoding="utf-8")
    print({c["seed"]: (sum(c["on"]), len(c["onsets"])) for c in cases})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
