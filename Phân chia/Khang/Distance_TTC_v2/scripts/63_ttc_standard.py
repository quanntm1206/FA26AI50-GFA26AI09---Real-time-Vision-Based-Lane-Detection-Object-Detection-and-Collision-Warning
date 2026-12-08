"""v7: TTC / FCW reported the standard way, on the final system's D1 tracks (ADAS_Pipeline_v1 E1-near rows, 16 sequences
without 0018/0019; reference = nearest face; TTC = scale change, which the distance prior does not change).

  /d/adas_work/.venv/Scripts/python.exe scripts/63_ttc_standard.py [--rows <ADAS outputs/..._e1near>]

1. Motion-in-depth error MiD = |log eta_hat - log eta_gt| * 1e4, eta = Z(t+dt)/Z(t) = 1 - dt/TTC (Yang & Ramanan CVPR 2020;
   Badki et al. CVPR 2021), on approaching objects.
2. TTC error by GT-TTC bin: MAE, median, p90, signed mean.
3. FCW events per GT track in the fixed corridor (|X| <= half width): onset = first frame with GT TTC <= Warning; predicted
   onset = first frame with level >= Warning and the object predicted in path; lead time, event recall, false events / hour.
4. Threshold sweep of the predicted warning threshold against the fixed GT threshold (precision / recall, object frames),
   and the design thresholds next to NHTSA FCW NCAP (2.0 / 2.1 / 2.4 s) and Euro NCAP 2026 (1.7 s)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import load_config, out_dir, root, write_json

DEFAULT_ROWS = "ADAS_Pipeline_v1/outputs/20261030T104806Z_e1near"
EXCLUDE = {"0018", "0019"}
HALF_W = 1.75  # ADAS_Pipeline_v1 corridor.half_width_m
TTC_BINS = [0, 1.5, 2.7, 5, 10]
SWEEP = [1.0, 1.5, 1.7, 2.0, 2.1, 2.4, 2.7, 3.0, 3.5, 4.0]
STANDARDS = {
    "NHTSA FCW NCAP, lead stopped": 2.1,
    "NHTSA, lead decelerating": 2.4,
    "NHTSA, lead slower": 2.0,
    "Euro NCAP 2026 FCW TTC (green)": 1.7,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=DEFAULT_ROWS)
    args = ap.parse_args()
    cfg = load_config()
    t = cfg["ttc"]
    dt, warn, crit, mx = 1.0 / t["fps"], t["warn_s"], t["critical_s"], t["max_ttc_s"]
    rows = Path(args.rows) if Path(args.rows).is_absolute() else root() / args.rows
    near = pd.read_csv(rows / "frames_near_V2M.csv", dtype={"seq": str})
    old = pd.read_csv(rows / "frames_old_H_eff_center.csv", dtype={"seq": str})
    keep = ~near.seq.isin(EXCLUDE)
    d = near[keep].copy()
    d["in_path_hat"] = (
        old.loc[keep, "lateral_hat"].abs().to_numpy() <= HALF_W
    )  # L1 lateral, as the pipeline
    d["in_path_gt"] = d.X.abs() <= HALF_W
    minutes = None
    stats = json.loads(
        (rows.parent / "20261028T130305Z_e1" / "lane_stats.json").read_text()
    )
    frames = sum(stats[s]["frames"] for s in d.seq.unique())
    hours = frames / t["fps"] / 3600.0
    res = dict(
        rows=str(rows),
        sequences=sorted(d.seq.unique()),
        video_hours=hours,
        n_rows=int(len(d)),
    )

    # 1-2. approaching objects with GT TTC in (dt, max]
    a = d[
        (d.ttc_gt_near > dt)
        & (d.ttc_gt_near <= mx)
        & d.ttc_sc.notna()
        & (d.ttc_sc > dt)
    ]
    eta_gt, eta_hat = 1 - dt / a.ttc_gt_near, 1 - dt / a.ttc_sc
    mid = np.abs(np.log(eta_hat) - np.log(eta_gt)) * 1e4
    err = a.ttc_sc - a.ttc_gt_near
    res["mid"] = dict(
        n=int(len(a)), mean=float(mid.mean()), median=float(np.median(mid))
    )
    res["coverage"] = float(
        len(a) / ((d.ttc_gt_near > dt) & (d.ttc_gt_near <= mx)).sum()
    )
    res["ttc_error_by_gt_bin"] = {}
    for lo, hi in zip(TTC_BINS[:-1], TTC_BINS[1:]):
        m = (a.ttc_gt_near > lo) & (a.ttc_gt_near <= hi)
        e = err[m]
        res["ttc_error_by_gt_bin"][f"{lo}-{hi}"] = dict(
            n=int(m.sum()),
            mae=float(e.abs().mean()),
            median_abs=float(e.abs().median()),
            p90_abs=float(e.abs().quantile(0.9)),
            signed_mean=float(e.mean()),
            mid_mean=float(mid[m].mean()),
        )

    # 3. events per GT track
    ev = []
    for (s, tid), g in d.sort_values("frame").groupby(["seq", "track_id"]):
        gt_on = g[(g.ttc_gt_near > 0) & (g.ttc_gt_near <= warn) & g.in_path_gt]
        pr_on = g[(g.lvl_sc >= 1) & g.in_path_hat]
        ev.append(
            dict(
                seq=s,
                track=int(tid),
                cls=g.cls.iloc[0],
                is_gt=len(gt_on) > 0,
                is_pred=len(pr_on) > 0,
                gt_onset=int(gt_on.frame.min()) if len(gt_on) else None,
                pred_onset=int(pr_on.frame.min()) if len(pr_on) else None,
                min_gt_ttc=float(g.ttc_gt_near[g.ttc_gt_near > 0].min())
                if (g.ttc_gt_near > 0).any()
                else None,
            )
        )
    ev = pd.DataFrame(ev)
    tp = ev[ev.is_gt & ev.is_pred]
    lead = (
        tp.gt_onset - tp.pred_onset
    ) * dt  # > 0: warned before the GT TTC fell below the Warning threshold
    res["fcw_events"] = dict(
        gt_events=int(ev.is_gt.sum()),
        detected=int(len(tp)),
        recall=float(len(tp) / max(ev.is_gt.sum(), 1)),
        false_events=int((ev.is_pred & ~ev.is_gt).sum()),
        false_events_per_hour=float((ev.is_pred & ~ev.is_gt).sum() / hours),
        precision=float(len(tp) / max(ev.is_pred.sum(), 1)),
        lead_time_s=dict(
            median=float(lead.median()),
            p10=float(lead.quantile(0.1)),
            p90=float(lead.quantile(0.9)),
            share_warned_before_gt=float((lead >= 0).mean()),
        )
        if len(tp)
        else None,
    )

    # 4. threshold sweep (object frames in the corridor), GT positive = GT TTC <= warn and GT in path
    pos = (d.ttc_gt_near > 0) & (d.ttc_gt_near <= warn) & d.in_path_gt
    sweep = {}
    for th in SWEEP:
        pred = (d.ttc_sc > 0) & (d.ttc_sc <= th) & d.in_path_hat
        tpf = int((pred & pos).sum())
        sweep[str(th)] = dict(
            precision=tpf / max(int(pred.sum()), 1),
            recall=tpf / max(int(pos.sum()), 1),
            false_alert_frames_per_min=int((pred & ~pos).sum()) / (hours * 60),
        )
    res["threshold_sweep_vs_gt_warn"] = dict(
        gt_threshold_s=warn, by_pred_threshold=sweep
    )
    res["design_vs_standards"] = dict(
        design=dict(warning=warn, critical=crit),
        standards=STANDARDS,
        note="KITTI replay is not a track test (no POV kinematics, no 7-trial protocol)",
    )
    run = out_dir(cfg, "ttc_standard")
    ev.to_csv(run / "fcw_events.csv", index=False)
    write_json(run / "ttc_standard.json", res, cfg, n_samples=len(a))
    print(
        json.dumps(
            {
                k: res[k]
                for k in ("mid", "coverage", "ttc_error_by_gt_bin", "fcw_events")
            },
            indent=1,
        )
    )
    print(
        {k: (round(v["precision"], 3), round(v["recall"], 3)) for k, v in sweep.items()}
    )
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
