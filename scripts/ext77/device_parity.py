"""amendment 77 on-device check: NaiveShadow.kt (naive.csv of a two_tier=visual run) vs the Python mirror on the same run's tracks.csv +
metrics.csv; >= 99 % of lead rows must agree on naive_level (and TTC within 1e-6 s). Also prints FPS / p95 frame time of the run.

  python scripts/ext77/device_parity.py --run E:/adastest_data/runs/a77_parity/20261004_082052_OURS --out E:/week_runs/a77/device_parity.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import naive_shadow as ns  # noqa: E402

SHARE_MIN = 0.99


def compare(run: Path) -> dict:
    tr = pd.read_csv(run / "tracks.csv")
    met = pd.read_csv(run / "metrics.csv", low_memory=False)
    dev = pd.read_csv(run / "naive.csv")
    mir = ns.shadow(tr, metrics=met)
    j = mir.merge(dev, on=["t_ns", "track_id"], how="outer", suffixes=("_py", "_kt"), indicator=True)
    both = j[j["_merge"] == "both"]
    lv = float(np.mean(both["naive_level_py"].to_numpy() == both["naive_level_kt"].to_numpy())) if len(both) else 0.0
    a, b = both["naive_ttc_s_py"].to_numpy(float), both["naive_ttc_s_kt"].to_numpy(float)
    ttc_ok = float(np.mean((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= 1e-6))) if len(both) else 0.0
    m = met.dropna(subset=["video_ms"])
    t = m["t_ns"].to_numpy(float)
    fps = (len(t) - 1) / ((t[-1] - t[0]) / 1e9) if len(t) > 1 else None
    return {"lead_rows_mirror": int(len(mir)), "rows_device": int(len(dev)), "joined": int(len(both)),
            "only_mirror": int((j["_merge"] == "left_only").sum()), "only_device": int((j["_merge"] == "right_only").sum()),
            "level_share": lv, "ttc_share": ttc_ok, "device_naive_level_counts": dev["naive_level"].value_counts().to_dict(),
            "fps": fps, "p95_total_ms": float(np.percentile(pd.to_numeric(m["total_ms"], errors="coerce").dropna(), 95)),
            "pass": bool(len(both) >= 0.99 * len(mir) and lv >= SHARE_MIN and ttc_ok >= SHARE_MIN)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    r = compare(a.run)
    a.out.write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    print(json.dumps(r, default=str))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
