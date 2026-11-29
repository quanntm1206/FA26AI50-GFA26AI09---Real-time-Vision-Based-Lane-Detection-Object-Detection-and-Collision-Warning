"""addendum 75c: collect the LYNE_PHONE runs (scripts/phone/run_lyne_phone.ps1) into the system layout of amendment 75 + runtime summary.

  python scripts/ext75/lyne_phone_collect.py --src /mnt/e/adastest_data/runs/lyne_phone --dst /mnt/f/a75_runs/LYNE_PHONE/a73/replay \
      --runtime /mnt/e/week_runs/a75/LYNE_PHONE_runtime.json

Each <src>/<seg>/ (tracks.csv, frames.csv, perf.csv, meta.txt, host_power.csv) -> <dst>/T_<seg>/{tracks.csv, run.json, headless.json}.
Runtime per run: fusion fps = fusion frames / clip span, latency = result - submit wall ms (p50 / p95), dropped share = dropped / (dropped +
processed) of Lyne's PerfMonitor, thermal minutes = perf rows with thermal != none / 60, battery % / h from host_power.csv.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def runtime(run: Path) -> dict:
    fr = pd.read_csv(run / "frames.csv")
    pf = pd.read_csv(run / "perf.csv")
    hp = pd.read_csv(run / "host_power.csv")
    span_s = (fr.video_ms.max() - fr.video_ms.min()) / 1000.0
    lat = (fr.result_wall_ms - fr.submit_wall_ms).to_numpy(float)
    last = pf.iloc[-1]
    wall_h = (pf.wall_ms.max() - pf.wall_ms.min()) / 3.6e6
    b0, b1 = hp.set_index("when").loc["start", "level"], hp.set_index("when").loc["end", "level"]
    return {"run": run.name, "fusion_frames": int(len(fr)), "span_s": round(float(span_s), 1), "fps": round(len(fr) / span_s, 2),
            "lat_p50_ms": round(float(np.percentile(lat, 50)), 1), "lat_p95_ms": round(float(np.percentile(lat, 95)), 1),
            "object_ms_ema_median": round(float(pf.object_ms.median()), 1), "lane_ms_ema_median": round(float(pf.lane_ms.median()), 1),
            "dropped_share": round(float(last.dropped) / max(float(last.dropped + last.processed), 1.0), 3),
            "thermal_min": round(float((pf.thermal.astype(str) != "none").sum()) / 60.0, 1),
            "degrade_max": int(pf.degrade.max()), "backend": str(last.backend), "tier": str(last.tier), "input": int(last.input),
            "battery_pct_per_h": round(float(b0 - b1) / wall_h, 1) if wall_h > 0 else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    a = ap.parse_args(argv)
    rows = []
    for run in sorted(p for p in a.src.iterdir() if p.is_dir() and (p / "DONE").is_file() and "attempt" not in p.name):
        seg = run.name
        d = a.dst / f"T_{seg}"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run / "tracks.csv", d / "tracks.csv")
        rc = {"range": "lyne_native", "ttc": "lyne_native", "lead": "lyne_native", "device": "a73", "addendum": "75c"}
        (d / "run.json").write_text(json.dumps({"mode": "ext75_lyne_phone", "settings": {"run_config": rc}}), encoding="utf-8")
        (d / "headless.json").write_text(json.dumps({"video": f"LaneTeach_{seg}.mp4", "run_config": rc}), encoding="utf-8")
        rows.append(runtime(run))
    tot = {k: round(float(np.median([r[k] for r in rows])), 2) for k in ("fps", "lat_p50_ms", "lat_p95_ms", "dropped_share", "battery_pct_per_h")
           if rows and all(r[k] is not None for r in rows)}
    tot["thermal_min_total"] = round(sum(r["thermal_min"] for r in rows), 1)
    a.runtime.write_text(json.dumps({"median_over_runs": tot, "per_run": rows}, indent=1), encoding="utf-8")
    print(json.dumps({"runs": len(rows), "median_over_runs": tot}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
