"""amendment 15 step 2: TTC rules R0..R3 on the PC KITTI rows of ADAS_Pipeline_v1 (scripts/32_run_methods_kitti.py, range v2m).

Joins rows_<seq>.csv of the v2m_filter run (ekf_h TTC) and of the v2m_math run (T3 TTC) on (frame, track_id) (same detector + tracker,
same boxes), builds the rule TTC and recomputes the level of every row with ONE function for every rule (scripts/phone/v13_replay.level_of:
ttc_gate on40 with the track history since its first row, closing > 0.5 m/s, 2.7 / 1.5 s; no hysteresis):
  R0 = ekf_h;  R1 = T3;  R2 = min(T3, ekf_h);  R3 = ekf_h when the range <= 15 m or T3 is missing, else T3.
Output per rule and sequence: a phone-format run folder (v13_rows_to_tracks.to_tracks; run_config range pc_v2m, ttc pc_<rule>, lead pc) for
scripts/phone/kitti_replay_score.py.

  python scripts/eval/v15_combine.py --filter <utc>_v13_methods/v2m_filter --math <utc>_v13_methods/v2m_math --out D:/FA26AI71_pipe/as_runs/v15
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "phone"))
from v13_rows_to_tracks import to_tracks  # noqa: E402
from v13_replay import level_of  # noqa: E402

NEAR_M = 15.0
RULES = ("R0", "R1", "R2", "R3")


def rule_ttc(rule: str, ekf: float, t3: float, rng: float) -> float:
    e = ekf if ekf is not None and np.isfinite(ekf) else np.nan
    m = t3 if t3 is not None and np.isfinite(t3) else np.nan
    if rule == "R0":
        return e
    if rule == "R1":
        return m
    if rule == "R2":
        return np.nanmin([e, m]) if np.isfinite(e) or np.isfinite(m) else np.nan
    if rule == "R3":
        return e if (np.isfinite(rng) and rng <= NEAR_M) or not np.isfinite(m) else m
    raise ValueError(rule)


def combine(f: pd.DataFrame, m: pd.DataFrame, rule: str, fps: float = 10.0) -> pd.DataFrame:
    j = f.merge(m[["frame", "track_id", "ttc_s"]].rename(columns={"ttc_s": "ttc_t3"}), on=["frame", "track_id"], how="left")
    first = j.groupby("track_id").frame.transform("min")
    hist = (j.frame - first) / fps
    j["ttc_s"] = [rule_ttc(rule, e, t, z) for e, t, z in zip(j.ttc_s, j.ttc_t3, j.z_m)]
    j["level"] = [level_of(z, t, h) for z, t, h in zip(j.z_m, j.ttc_s, hist)]
    return j.drop(columns=["ttc_t3"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--filter", type=Path, required=True)
    ap.add_argument("--math", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=10.0)
    a = ap.parse_args(argv)
    n, mism = 0, {}
    for ff in sorted(a.filter.glob("rows_*.csv")):
        seq = ff.stem.split("_", 1)[1]
        mf = a.math / ff.name
        f, m = pd.read_csv(ff), pd.read_csv(mf)
        mism[seq] = int(len(f) != len(m) or not np.allclose(f[["x1", "y1", "x2", "y2"]].to_numpy(), m[["x1", "y1", "x2", "y2"]].to_numpy()))
        for rule in RULES:
            d = a.out / f"v2m_{rule}_{seq}"
            d.mkdir(parents=True, exist_ok=True)
            to_tracks(combine(f, m, rule, a.fps), a.fps).to_csv(d / "tracks.csv", index=False)
            (d / "headless.json").write_text(json.dumps({"video": f"kitti_{seq}.mp4"}), encoding="utf-8")
            (d / "run.json").write_text(json.dumps({"settings": {"run_config": {"range": "pc_v2m", "ttc": f"pc_{rule}", "lead": "pc"}}}),
                                        encoding="utf-8")
            n += 1
    print(json.dumps({"runs_written": n, "box_mismatch_seqs": [s for s, v in mism.items() if v]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
