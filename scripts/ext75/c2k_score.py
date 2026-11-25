"""amendment 75: comma2k19 scoring of any system's tracks.csv runs with openpilot's radar lead (same definitions as amendments 42 / 44 / 58,
scripts/oprun/c2k_port_check.py): onset = rising edge of the lead level (loso_eval.run_onsets; level >= 1 and level 2 separately);
radar-true onset = radar TTC (dRel / -vRel, vRel < 0, status) <= 4.0 s within [t - 0.5, t + 1.5] s; false / h with an exact Poisson 95 %
interval over the exposure of the scored segments; hard-brake event warned = an onset in [t0 - 3.0, t0 + 0.5] s (c2k hard_brake_events.json);
lead range vs radar: lead rows matched to the nearest radar sample (<= 0.1 s) with status and dRel in [10, 60] m, median |dx| and relative error.

  python scripts/ext75/c2k_score.py --runs F:/a75_runs/OP/c2k --out E:/week_runs/a75/OP_c2k_score.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phone"))
import loso_eval as le  # noqa: E402

def _p(win: str) -> Path:
    """Windows path, or its WSL /mnt/<drive> form when run under WSL."""
    p = Path(win)
    return p if p.exists() else Path("/mnt/" + win[0].lower() + win[2:])


RADAR = _p("E:/week_runs/a58/c2k_radar")
EVENTS = _p("E:/week_runs/c2k/hard_brake_events.json")
SEG_RE = re.compile(r"(c\d{3})")
TTC_TRUE = 4.0
LEAD_RANGE = (10.0, 60.0)


def radar_ttc_min(rd: pd.DataFrame, t: float) -> float:
    w = rd[(rd.t >= t - 0.5) & (rd.t <= t + 1.5) & (rd.status == 1) & (rd.vRel < 0)]
    return float((w.dRel / -w.vRel).min()) if len(w) else float("inf")


def onsets(tr: pd.DataFrame, min_level: int) -> list[float]:
    lead = tr[pd.to_numeric(tr.is_lead, errors="coerce").fillna(0) == 1].copy()
    lead["t"] = pd.to_numeric(lead.video_ms, errors="coerce") / 1000.0
    lead["lv"] = pd.to_numeric(lead.level, errors="coerce").fillna(0)
    lead = lead.sort_values(["t", "lv"], ascending=[True, False]).drop_duplicates("t")
    on = (lead.lv >= min_level).to_numpy()
    prev = np.r_[False, on[:-1]]
    gap = np.r_[np.inf, np.diff(lead.t.to_numpy())] > 1.0          # a lead lost for > 1 s restarts the edge
    return lead.t.to_numpy()[on & (~prev | gap)].tolist()


def range_pairs(tr: pd.DataFrame, rd: pd.DataFrame) -> pd.DataFrame:
    lead = tr[pd.to_numeric(tr.is_lead, errors="coerce").fillna(0) == 1].copy()
    lead["t"] = pd.to_numeric(lead.video_ms, errors="coerce") / 1000.0
    lead["r"] = pd.to_numeric(lead.range_m, errors="coerce")
    lead = lead.dropna(subset=["t", "r"]).sort_values("t")
    r = rd[(rd.status == 1) & rd.dRel.between(*LEAD_RANGE)].sort_values("t")
    if lead.empty or r.empty:
        return pd.DataFrame(columns=["r", "dRel"])
    j = np.clip(np.searchsorted(r.t.to_numpy(), lead.t.to_numpy()), 1, len(r) - 1)
    rt = r.t.to_numpy()
    k = np.where(np.abs(rt[j - 1] - lead.t.to_numpy()) <= np.abs(rt[j] - lead.t.to_numpy()), j - 1, j)
    ok = np.abs(rt[k] - lead.t.to_numpy()) <= 0.1
    return pd.DataFrame({"r": lead.r.to_numpy()[ok], "dRel": r.dRel.to_numpy()[k[ok]]})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    events = json.loads(EVENTS.read_text(encoding="utf-8"))["events"]
    res_on = {1: [], 2: []}
    pairs, expo = [], 0.0
    for run in sorted(p for p in a.runs.iterdir() if (p / "tracks.csv").is_file()):
        m = SEG_RE.search(run.name)
        if not m or not (RADAR / f"{m.group(1)}_radar.csv").is_file():
            continue
        seg = m.group(1)
        rd = pd.read_csv(RADAR / f"{seg}_radar.csv")
        tr = pd.read_csv(run / "tracks.csv")
        expo += float(rd.t.max() - max(rd.t.min(), 0.0))
        for lv in (1, 2):
            for t in onsets(tr, lv):
                res_on[lv].append({"seg": seg, "t_s": round(t, 2), "radar_ttc_min": radar_ttc_min(rd, t)})
        pairs.append(range_pairs(tr, rd))
    h = expo / 3600.0
    out = {"runs": str(a.runs), "exposure_h": round(h, 3)}
    for lv in (1, 2):
        df = pd.DataFrame(res_on[lv], columns=["seg", "t_s", "radar_ttc_min"])
        nt = int((df.radar_ttc_min <= TTC_TRUE).sum())
        nf = int(len(df) - nt)
        lo, hi = le.poisson_ci(nf, h)
        warned = [any(r["seg"] == e["seg"] and e["t0"] - 3.0 <= r["t_s"] <= e["t0"] + 0.5 for r in res_on[lv]) for e in events]
        out[f"level{lv}"] = {"onsets": int(len(df)), "radar_true": nt, "radar_false": nf, "false_per_h": round(nf / h, 2),
                             "false_ci95": [round(lo, 2), round(hi, 2)], "ppv": round(nt / len(df), 3) if len(df) else None,
                             "hard_brake_warned": f"{sum(warned)}/{len(events)}"}
    p = pd.concat(pairs) if pairs else pd.DataFrame(columns=["r", "dRel"])
    if len(p):
        out["lead_range_vs_radar"] = {"pairs": int(len(p)), "median_abs_dx_m": round(float((p.r - p.dRel).abs().median()), 2),
                                      "median_rel_err": round(float(((p.r - p.dRel).abs() / p.dRel).median()), 3),
                                      "median_signed_dx_m": round(float((p.r - p.dRel).median()), 2)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
