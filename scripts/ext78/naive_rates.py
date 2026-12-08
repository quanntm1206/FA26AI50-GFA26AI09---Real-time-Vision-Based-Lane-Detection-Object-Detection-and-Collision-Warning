"""amendment 78 F78: per lead row of each phone run, the N* rate (1 / naive_ttc of the amendment 77 mirror) and its sigma
sqrt(2) x sigma_e / (h x dt) (sigma_e = kf.sigma_e of depth_ttc_v1.json, h = box height of the newest N* sample, dt = N* window span).

  python scripts/ext78/naive_rates.py --runs E:/week_runs/tier2/T --out E:/week_runs/a78/naive
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ext77"))
import naive_shadow as ns  # noqa: E402

PARAMS = ROOT / "apps" / "android" / "app" / "src" / "proto" / "assets" / "depth_ttc_v1.json"


def rates(sh: pd.DataFrame, sigma_e: float) -> pd.DataFrame:
    ttc = sh["naive_ttc_s"].to_numpy(float)
    h, dt = sh["naive_h_px"].to_numpy(float), sh["naive_dt_s"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(np.isfinite(ttc) & (ttc > 0), 1.0 / ttc, np.nan)
        sig = np.where(np.isfinite(h) & np.isfinite(dt) & (h > 0) & (dt > 0), math.sqrt(2.0) * sigma_e / (h * dt), np.nan)
    return pd.DataFrame({"video_ms": sh["video_ms"], "track_id": sh["track_id"], "naive_rate": rate, "naive_sigma": sig})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    sigma_e = float(json.loads(PARAMS.read_text(encoding="utf-8"))["ttc"]["kf"]["sigma_e"])
    for run in sorted(p for p in a.runs.iterdir() if (p / "tracks.csv").is_file()):
        sh = ns.shadow(pd.read_csv(run / "tracks.csv"), metrics=pd.read_csv(run / "metrics.csv", low_memory=False))
        r = rates(sh, sigma_e)
        (a.out / run.name).mkdir(parents=True, exist_ok=True)
        r.to_csv(a.out / run.name / "naive.csv", index=False)
        print(run.name, len(r), "with rate", int(np.isfinite(r["naive_rate"]).sum()), "median sigma", float(np.nanmedian(r["naive_sigma"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
