"""amendment 77 control C1: the N* mirror on the raw amendment 74 NAIVE phone runs must reproduce the logged lead range_m, level and
level>=1 onsets (thresholds in app_fps_protocol_v1 amendment_77.shadow_naive.control_C1). Writes a json and exits 1 on failure.

  python scripts/ext77/control_c1.py --runs E:/adastest_data/runs/compare_v1a --out E:/week_runs/a77/control_c1.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "phone"))
import loso_eval as le  # noqa: E402
import naive_shadow as ns  # noqa: E402

RANGE_TOL_M = 0.01
SHARE_MIN = 0.99
ONSET_TOL_S = 0.5


def onsets(video_ms: np.ndarray, level: np.ndarray) -> list[float]:
    df = pd.DataFrame({"video_ms": video_ms, "is_lead": 1, "level": level, "ttc_s": np.nan})
    return [t for t, _ in le.run_onsets(df)]


def check_run(tracks: pd.DataFrame, metrics: pd.DataFrame | None = None) -> dict:
    sh = ns.shadow(tracks, metrics=metrics)
    lead = tracks[pd.to_numeric(tracks["is_lead"], errors="coerce") == 1].sort_values("t_ns", kind="stable").reset_index(drop=True)
    assert len(lead) == len(sh) and (lead["t_ns"].to_numpy() == sh["t_ns"].to_numpy()).all()
    logged_r = pd.to_numeric(lead["range_m"], errors="coerce").to_numpy(float)
    det = (lead["predicted"].astype(int) == 0).to_numpy() & np.isfinite(logged_r)
    d = np.abs(sh["naive_range_m"].to_numpy(float)[det] - logged_r[det])
    range_ok = float(np.mean(np.nan_to_num(d, nan=np.inf) <= RANGE_TOL_M)) if det.any() else 1.0
    lv_log = pd.to_numeric(lead["level"], errors="coerce").fillna(0).astype(int).to_numpy()
    lv_ok = float(np.mean(lv_log == sh["naive_level"].to_numpy()))
    o_log = onsets(lead["video_ms"].to_numpy(float), lv_log)
    o_mir = onsets(sh["video_ms"].to_numpy(float), sh["naive_level"].to_numpy())
    paired = len(o_log) == len(o_mir) and all(abs(a - b) <= ONSET_TOL_S for a, b in zip(o_log, o_mir))
    return {"lead_rows": int(len(lead)), "range_rows": int(det.sum()), "range_share_within_0.01m": range_ok,
            "range_max_abs_m": float(np.nanmax(d)) if det.any() else 0.0, "level_share": lv_ok,
            "onsets_logged": len(o_log), "onsets_mirror": len(o_mir), "onsets_match": bool(paired),
            "pass": bool(range_ok >= SHARE_MIN and lv_ok >= SHARE_MIN and paired)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = {}
    for run in sorted(p for p in a.runs.iterdir() if p.name.endswith("_NAIVE") and (p / "tracks.csv").is_file()):
        met = run / "metrics.csv"
        res[run.name] = check_run(pd.read_csv(run / "tracks.csv"), pd.read_csv(met) if met.is_file() else None)
        print(run.name, json.dumps(res[run.name]))
    ok = bool(res) and all(v["pass"] for v in res.values())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"runs": res, "pass": ok}, indent=1), encoding="utf-8")
    print("C1", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
