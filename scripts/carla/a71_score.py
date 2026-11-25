"""amendment 71: NHTSA NCAP FCW scenarios in CARLA (app_fps_protocol_v1 amendment_71).

Per trial (episode): GT TTC at the audible onset (imm_rows gt_ttc_at_aud) >= the NHTSA line (LVS = CCRs 2.1 s, LVM = CCRm 2.0 s,
LVD = CCRb 2.4 s); no onset -> fail. Scenario passes with >= 5 / 7 trials; OVERALL PASS only if all three pass. Descriptive: the same at
the level-1 onset (gt_ttc_at_l1), lead times, dry-noon subset (ClearNoon, CloudyNoon).

  python scripts/carla/a71_score.py --rows F:/a71_pc/scores/imm_rows.csv --out E:/week_runs/a71/a71_score.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

LINE = {"CCRs": ("LVS", 2.1), "CCRm": ("LVM", 2.0), "CCRb": ("LVD", 2.4)}
MIN_PASS = 5
DRY = ("ClearNoon", "CloudyNoon")


def score(rows: pd.DataFrame) -> dict:
    out = {}
    for scen, (name, line) in LINE.items():
        g = rows[rows.scenario == scen]
        aud = pd.to_numeric(g.gt_ttc_at_aud, errors="coerce")
        l1 = pd.to_numeric(g.gt_ttc_at_l1, errors="coerce")
        p_aud = (aud >= line - 1e-9) & aud.notna()
        p_l1 = (l1 >= line - 1e-9) & l1.notna()
        dry = g.episode.str.contains("|".join(f"_{w}_" for w in DRY))
        out[name] = {"scenario": scen, "line_s": line, "trials": int(len(g)), "collisions": int(g.collision.sum()),
                     "audible_pass": int(p_aud.sum()), "audible_no_onset": int(aud.isna().sum()),
                     "gt_ttc_at_aud": [None if pd.isna(x) else round(float(x), 2) for x in aud],
                     "pass": bool(p_aud.sum() >= MIN_PASS),
                     "level1_pass_descriptive": int(p_l1.sum()), "gt_ttc_at_l1": [None if pd.isna(x) else round(float(x), 2) for x in l1],
                     "median_lead_aud_s": float(pd.to_numeric(g.lead_aud, errors="coerce").median()) if len(g) else None,
                     "median_lead_l1_s": float(pd.to_numeric(g.lead_l1, errors="coerce").median()) if len(g) else None,
                     "dry_noon_audible_pass": f"{int(p_aud[dry].sum())}/{int(dry.sum())}"}
    out["OVERALL"] = "PASS" if all(out[n]["pass"] for n, _ in LINE.values()) else "FAIL"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = score(pd.read_csv(a.rows))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    print("OVERALL", res["OVERALL"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
