"""amendment 74 scoring: on-device OURS vs NAIVE (and S0 / B12 PC replays) on the 11 A73 evaluation segments (app_fps_protocol_v1 amendment_74).

Accuracy per arm: false level>=1 / h and false audible / h with unlabelled onsets counted invalid (pessimistic) and neutral (optimistic),
valid threats caught, imminent caught, PPV (Wilson 95 %), exact Poisson 95 %. Paired segment bootstrap (10000, seed 74) of OURS - other; a
difference is claimed only when the interval excludes 0 under both countings. Runtime per device run: FPS = frames / wall time, p95
total_ms, minutes at thermal >= MODERATE, battery % / h. Parity: share of B12-replay level>=1 onsets with an OURS device onset within 1 s.

  python scripts/phone/compare_score.py --device /mnt/e/adastest_data/runs/compare_v1 --s0 /mnt/e/week_runs/a59/replay/S0 \
      --b12 /mnt/e/week_runs/a68/replay/B12/m2 --out /mnt/e/week_runs/a74/compare_score.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import loso_eval as le
import stats_s0_s12 as st
import tier_eval as te

THERMAL_HOT = {"MODERATE", "SEVERE", "CRITICAL", "EMERGENCY", "SHUTDOWN"}


def view(device: Path, arm: str, dst: Path) -> Path:
    """Symlink dir of the device runs of one arm (folder names <segment>_<ARM>)."""
    dst.mkdir(parents=True, exist_ok=True)
    for run in device.iterdir():
        if run.name.endswith(f"_{arm}") and (run / "DONE").exists():
            link = dst / run.name
            if not link.exists():
                os.symlink(run, link)
    return dst


def per_segment(d: Path, lab_lvl, lab_t) -> dict[str, dict]:
    cls = le.classify(le.load_point(d), lab_lvl)
    runs = te.load_runs(d)
    by_seg = {s: g.reset_index(drop=True) for s, g in lab_t.groupby("segment")}
    out = {}
    for s, c in cls.items():
        a = te.score_segment("I0", runs[s]["audible"], by_seg[s], c["dur_s"]) if s in runs and s in by_seg else None
        n_unl = len(c["unlabelled"])
        out[s] = {"hours": c["dur_s"] / 3600.0, "valid_set": sorted(c["valid"]),
                  "l1_invalid": c["invalid"], "l1_invalid_opt": c["invalid"] - n_unl, "l1_valid_onsets": c["n"] - c["invalid"] - c["neutral"],
                  "aud_invalid": a["invalid"] if a else 0, "aud_invalid_opt": (a["invalid"] - a["unlabelled"]) if a else 0,
                  "aud_valid_onsets": (a["audible"] - a["invalid"] - a["neutral"]) if a else 0,
                  "imm_total": a["imminent_total"] if a else 0, "imm_caught": a["imminent_caught"] if a else 0}
    return out


def summary(seg: dict[str, dict]) -> dict:
    h = sum(v["hours"] for v in seg.values())
    out = {"hours": h, "segments": len(seg), "valid_threats_caught": sum(len(v["valid_set"]) for v in seg.values()),
           "imminent": f"{sum(v['imm_caught'] for v in seg.values())}/{sum(v['imm_total'] for v in seg.values())}"}
    for k in ("l1", "aud"):
        for mode, key in (("pess", f"{k}_invalid"), ("opt", f"{k}_invalid_opt")):
            inv = sum(v[key] for v in seg.values())
            lo, hi = le.poisson_ci(inv, h)
            out[f"{k}_false_per_h_{mode}"] = {"value": inv / h, "poisson95": [lo, hi]}
        val = sum(v[f"{k}_valid_onsets"] for v in seg.values())
        inv = sum(v[f"{k}_invalid"] for v in seg.values())
        out[f"{k}_ppv_pess"] = {"value": val / (val + inv) if val + inv else None, "wilson95": st.wilson(val, val + inv)}
    return out


def paired(a: dict, b: dict, n: int = 10000, seed: int = 74) -> dict:
    """OURS (a) - other (b) per hour, paired over common segments, both countings + valid threats caught difference."""
    segs = sorted(set(a) & set(b))
    h = np.array([a[s]["hours"] for s in segs])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(segs), size=(n, len(segs)))
    out = {"segments": len(segs)}
    for k in ("l1_invalid", "l1_invalid_opt", "aud_invalid", "aud_invalid_opt"):
        x = np.array([a[s][k] for s in segs], float)
        y = np.array([b[s][k] for s in segs], float)
        d = (x[idx].sum(1) - y[idx].sum(1)) / h[idx].sum(1)
        out[k] = {"point": float((x.sum() - y.sum()) / h.sum()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    va = np.array([len(a[s]["valid_set"]) for s in segs], float)
    vb = np.array([len(b[s]["valid_set"]) for s in segs], float)
    dv = va[idx].sum(1) - vb[idx].sum(1)
    out["valid_caught_diff"] = {"point": int(va.sum() - vb.sum()), "ci95": [float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))]}
    for k in ("l1", "aud"):
        p, o = out[f"{k}_invalid"]["ci95"], out[f"{k}_invalid_opt"]["ci95"]
        out[f"{k}_claim"] = ("OURS fewer false" if p[1] < 0 and o[1] < 0 else "OURS more false" if p[0] > 0 and o[0] > 0
                             else "no measurable difference")
    return out


def runtime(device: Path, arm: str) -> dict:
    rows = []
    for run in sorted(device.iterdir()):
        if not (run.name.endswith(f"_{arm}") and (run / "DONE").exists()):
            continue
        m = pd.read_csv(run / "metrics.csv", usecols=["t_ns", "total_ms"])
        wall = (m.t_ns.max() - m.t_ns.min()) / 1e9
        th = pd.read_csv(run / "thermal.csv", usecols=["t_ns", "thermal_status"])
        dt = th.t_ns.diff().fillna(0) / 1e9
        hp = pd.read_csv(run / "host_power.csv").set_index("when")
        rows.append({"run": run.name, "fps": len(m) / wall if wall > 0 else None, "p95_total_ms": float(m.total_ms.quantile(0.95)),
                     "hot_min": float(dt[th.thermal_status.isin(THERMAL_HOT)].sum() / 60.0),
                     "battery_pct_per_h": float((hp.loc["start", "level"] - hp.loc["end", "level"]) / (wall / 3600.0)) if wall > 0 else None})
    df = pd.DataFrame(rows)
    if df.empty:
        return {"runs": 0}
    return {"runs": int(len(df)), "fps_mean": float(df.fps.mean()), "fps_min": float(df.fps.min()), "p95_total_ms_median": float(df.p95_total_ms.median()),
            "hot_min_total": float(df.hot_min.sum()), "battery_pct_per_h_mean": float(df.battery_pct_per_h.mean()), "per_run": rows}


def parity(device_view: Path, b12: Path) -> dict:
    dv, rp = le.load_point(device_view), le.load_point(b12)
    hit = tot = 0
    for s in sorted(set(dv) & set(rp)):
        td = np.array([t for t, _ in dv[s]["onsets"]], float)
        for t, _ in rp[s]["onsets"]:
            tot += 1
            hit += int(len(td) > 0 and np.min(np.abs(td - t)) <= 1.0)
    return {"replay_onsets": tot, "matched_within_1s": hit, "share": hit / tot if tot else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    for k in ("--device", "--s0", "--b12", "--out"):
        ap.add_argument(k, type=Path, required=True)
    a = ap.parse_args(argv)
    lab_lvl = le.load_labels(st.LABELS)
    lab_t = te.attach_tiers(te.load_label_table(st.LABELS), te.load_tiers(st.TIERS))
    views = {arm: view(a.device, arm, a.out.parent / f"view_{arm}") for arm in ("OURS", "NAIVE")}
    seg = {arm: per_segment(v, lab_lvl, lab_t) for arm, v in views.items()}
    seg["S0_replay"] = per_segment(a.s0, lab_lvl, lab_t)
    seg["B12_replay"] = per_segment(a.b12, lab_lvl, lab_t)
    res = {"summary": {k: summary(v) for k, v in seg.items()},
           "paired_OURS_minus": {k: paired(seg["OURS"], seg[k]) for k in ("NAIVE", "S0_replay")},
           "runtime": {arm: runtime(a.device, arm) for arm in ("OURS", "NAIVE")},
           "parity_OURS_device_vs_B12_replay": parity(views["OURS"], a.b12)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "runtime"}, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_run"} for k, v in res["runtime"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
