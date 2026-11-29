"""amendment 58 B: run the openpilot offline runner on the comma2k19 segments of E:/week_runs/c2k/index.txt and score it against the logged radar.

  python -m scripts.oprun.c2k_port_check --index E:/week_runs/c2k/index.txt --radar-dir E:/week_runs/a58/c2k_radar \
      --events E:/week_runs/c2k/hard_brake_events.json --out-dir E:/week_runs/a58/op_c2k --summary E:/week_runs/a58/c2k_summary.json

Radar = openpilot 0.5.2 live20.leadOne (dRel, vRel, status) from c2k_extract.py. Model lead = leadsV3[0] at t = 0 (x). Pairs: every model frame (20 Hz)
with the nearest radar sample (<= 0.1 s) that has status and dRel in [10, 60] m. Primary stats use frames with lead_prob[0] >= 0.5 (the model
claims a lead); stats without that gate and the coverage are reported next to them.
Onset labels as amendments 42 / 44: radar-true = radar TTC (dRel / -vRel, vRel < 0, status) <= 4.0 s (secondary 2.7 s) within [t - 0.5, t + 1.5] of the
onset; hard-brake event hit = an onset in [t0 - 3.0, t0 + 0.5] (c2k_events.py --recall).
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

LEAD_RANGE = (10.0, 60.0)
STOP_REL_ERR = 0.30
_MODEL = None


def seg_dir(p: str) -> Path:
    p = p.strip()
    return Path("E:/" + p[len("/mnt/e/"):]) if p.startswith("/mnt/e/") else Path(p)


def read_index(path: Path) -> dict[str, Path]:
    return {n: seg_dir(p) for n, p in (line.split(" ", 1) for line in path.read_text().splitlines() if line.strip())}


def _init(threads: int) -> None:
    global _MODEL
    from scripts.oprun import op_offline as o
    _MODEL = o.OpModel(threads=threads)


def _run_one(args: tuple) -> dict:
    name, seg, radar_dir, out_dir = args
    from scripts.oprun import op_offline as o
    t0 = time.time()
    out = Path(out_dir) / f"{name}.csv"
    ft = np.load(seg / "global_pose/frame_times")
    tt = ft - ft[0]
    cal = np.loadtxt(Path(radar_dir) / f"{name}_calib.csv", delimiter=",", skiprows=1, ndmin=2)
    eul = np.array([o.euler_from_extrinsic(r[1:13]) for r in cal]) if len(cal) else np.zeros((0, 3))

    def euler_at(t):
        if not len(cal):
            return np.zeros(3)
        return eul[max(int(np.searchsorted(cal[:, 0], t, side="right")) - 1, 0)]
    _MODEL.reset()
    _MODEL.hb = o.HardBrake()
    frames = ((float(tt[i]), float(tt[i]), img) for i, (_, _, img) in enumerate(o.video_frames(seg / "video.hevc", None)) if i < len(tt))
    rows = o.run_frames(_MODEL, frames, o.NEO_K, euler_at)
    ons = o.write_run(out, rows)
    return {"seg": name, "frames": len(rows), "onsets": len(ons), "wall_s": round(time.time() - t0, 1), "n_calib": len(cal)}


def cp_interval(k: int, n: int) -> list[float]:
    from scipy.stats import beta
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return [round(float(lo), 3), round(float(hi), 3)]


def poisson_ci(n: int, exposure_h: float) -> list[float]:
    from scipy.stats import chi2
    lo = 0.0 if n == 0 else chi2.ppf(0.025, 2 * n) / 2
    hi = chi2.ppf(0.975, 2 * (n + 1)) / 2
    return [round(float(lo / exposure_h), 2), round(float(hi / exposure_h), 2)]


def lead_pairs(model: pd.DataFrame, radar: pd.DataFrame) -> pd.DataFrame:
    """Model frames matched to the nearest radar sample (<= 0.1 s) with status and dRel in LEAD_RANGE."""
    r = radar[(radar.status == 1) & radar.dRel.between(*LEAD_RANGE)].sort_values("t")
    if r.empty or model.empty:
        return model.iloc[0:0].assign(dRel=np.zeros(0), vRel=np.zeros(0))
    rt = r.t.to_numpy()
    mt = model.t_s.to_numpy()
    j = np.clip(np.searchsorted(rt, mt), 1, len(rt) - 1) if len(rt) > 1 else np.zeros(len(mt), int)
    lo, hi = np.maximum(j - 1, 0), j
    idx = np.where(np.abs(rt[lo] - mt) <= np.abs(rt[hi] - mt), lo, hi)
    ok = np.abs(rt[idx] - mt) <= 0.1
    m = model[ok].copy()
    m["dRel"] = r.dRel.to_numpy()[idx[ok]]
    m["vRel"] = r.vRel.to_numpy()[idx[ok]]
    return m


def lead_stats(p: pd.DataFrame) -> dict:
    if p.empty:
        return {"n": 0}
    err = (p.lead_x - p.dRel).abs()
    rel = err / p.dRel
    return {"n": int(len(p)), "median_abs_dx_m": round(float(err.median()), 2), "median_rel_err": round(float(rel.median()), 3),
            "frac_within_20pct": round(float((rel <= 0.20).mean()), 3), "frac_within_10pct": round(float((rel <= 0.10).mean()), 3),
            "median_signed_dx_m": round(float((p.lead_x - p.dRel).median()), 2)}


def radar_ttc_min(radar: pd.DataFrame, t: float) -> float:
    w = radar[(radar.t >= t - 0.5) & (radar.t <= t + 1.5) & (radar.status == 1) & (radar.vRel < 0)]
    return float((w.dRel / -w.vRel).min()) if len(w) else float("inf")


def summarize(index: dict[str, Path], radar_dir: Path, out_dir: Path, events_json: Path) -> dict:
    pairs, expo_s, onsets, all_rows = [], 0.0, [], 0
    for n, seg in index.items():
        ft = np.load(seg / "global_pose/frame_times")
        expo_s += float(ft[-1] - ft[0])
        m = pd.read_csv(out_dir / f"{n}.csv")
        all_rows += len(m)
        r = pd.read_csv(radar_dir / f"{n}_radar.csv")
        pairs.append(lead_pairs(m, r).assign(seg=n))
        for t in pd.read_csv(out_dir / f"{n}_onsets.csv").onset_t_s:
            ttc = radar_ttc_min(r, float(t))
            has = bool(((r.t >= t - 0.5) & (r.t <= t + 1.5) & (r.status == 1)).any())
            onsets.append({"seg": n, "t_s": float(t), "radar_lead": has, "radar_ttc_min": None if not np.isfinite(ttc) else round(ttc, 2),
                           "radar_true_4s": bool(ttc <= 4.0), "radar_true_2p7s": bool(ttc <= 2.7)})
    P = pd.concat(pairs, ignore_index=True)
    gated = P[P.lead_prob >= 0.5]
    h = expo_s / 3600.0
    ev = json.loads(events_json.read_text())["events"]
    on = pd.DataFrame(onsets, columns=["seg", "t_s", "radar_lead", "radar_ttc_min", "radar_true_4s", "radar_true_2p7s"])
    hit = []
    for e in ev:
        sel = on[(on.seg == e["seg"]) & (on.t_s >= e["t0"] - 3.0) & (on.t_s <= e["t0"] + 0.5)]
        hit.append({"seg": e["seg"], "t0": e["t0"], "warned": bool(len(sel))})
    nh = sum(x["warned"] for x in hit)
    res = {
        "segments": len(index), "model_frames": all_rows, "exposure_h": round(h, 3), "plan_hours_a42": 3.122,
        "radar_range_m": list(LEAD_RANGE),
        "lead_vs_radar_gated_prob_ge_0p5": lead_stats(gated),
        "lead_vs_radar_all_frames": lead_stats(P),
        "model_lead_coverage_of_radar_frames": round(float((P.lead_prob >= 0.5).mean()), 3) if len(P) else None,
        "fcw_onsets": int(len(on)), "fcw_onsets_per_h": round(len(on) / h, 3), "fcw_onsets_per_h_ci95": poisson_ci(len(on), h),
        "onsets_with_radar_lead": int(on.radar_lead.sum()) if len(on) else 0,
        "onsets_radar_true_4s": int(on.radar_true_4s.sum()) if len(on) else 0,
        "onsets_radar_true_2p7s": int(on.radar_true_2p7s.sum()) if len(on) else 0,
        "onsets_radar_false_4s": int((~on.radar_true_4s.astype(bool)).sum()) if len(on) else 0,
        "hard_brake_events": len(ev), "hard_brake_events_warned": nh, "hard_brake_recall_ci95": cp_interval(nh, len(ev)),
        "hard_brake_detail": hit, "onsets": on.to_dict("records"),
    }
    med = res["lead_vs_radar_gated_prob_ge_0p5"].get("median_rel_err")
    res["stop_median_rel_err_gt_30pct"] = bool(med is None or med > STOP_REL_ERR)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--radar-dir", type=Path, required=True)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args(argv)
    index = read_index(a.index)
    if a.limit:
        index = dict(list(index.items())[:a.limit])
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    runs = []
    if not a.summarize_only:
        todo = [(n, s, str(a.radar_dir), str(a.out_dir)) for n, s in index.items() if a.force or not (a.out_dir / f"{n}_onsets.csv").is_file()]
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.threads,)) as ex:
            for r in ex.map(_run_one, todo):
                runs.append(r)
                print(json.dumps(r), flush=True)
    wall = round(time.time() - t0, 1)
    res = summarize(index, a.radar_dir, a.out_dir, a.events)
    res["run_wall_s"] = wall
    res["runs_executed"] = len(runs)
    a.summary.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("onsets", "hard_brake_detail")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
