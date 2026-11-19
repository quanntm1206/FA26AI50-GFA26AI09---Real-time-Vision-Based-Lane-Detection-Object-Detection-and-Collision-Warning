"""Score AdasTest group B runs (KITTI Tracking replay on the phone) against KITTI labels (app_test_protocol_v1 Q2).

Ground truth from Distance_TTC_v2 `dtt` (imported, not copied): tracking_io.read_labels / passes_filter, reference.z_nearest
(distance to the nearest face), audit_tracking.label_refs (GT TTC of the near face, LS over 5 frames), matching.greedy_match
(1-1, IoU >= yolo.match_iou, the detector-to-GT matching of dtt). Phone rows = tracks.csv; frame = rint(video_ms * fps / 1000).

Metrics per variant (run_config range x ttc):
  distance: AbsRel, delta<10 %, signed bias (relative), by class and by GT range bin 0-20 / 20-40 / 40+ m;
  TTC: MAE, median |error| on matched object-frames with GT TTC in (0, 10] s, coverage;
  FCW of the phone's lead (is_lead) only, GT positive = matched GT object in the corridor |X| <= 1.75 m with GT TTC <= 2.7 s:
  precision / recall over object-frames, false warnings per minute (rising edges of the lead's level >= 1 when its matched GT
  is not positive), level changes per lead track.
CI95 by bootstrap over sequences (2000, seed 17), paired differences vs the app baseline R0 (range app, ttc app).
Decision (spec Q2): a variant replaces the baseline only if the CI95 of the difference of its main metric (AbsRel for range
variants, TTC MAE for TTC variants) is entirely better and FCW recall does not drop by more than 10 % relative.

  python scripts/phone/kitti_replay_score.py --runs E:/adastest_data/runs/groupB --dtt "E:/Đồ án/Distance_TTC_v2" --out docs/reports/app/kitti_replay_v1.json
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HALF_W = 1.75
BINS = [(0, 20), (20, 40), (40, math.inf)]
N_BOOT, SEED = 2000, 17


def load_dtt(dtt_root: Path):
    sys.path.insert(0, str(dtt_root / "src"))
    from dtt import tracking_io as tio  # noqa: E402
    from dtt.audit_tracking import label_refs  # noqa: E402
    from dtt.matching import greedy_match  # noqa: E402
    return tio, label_refs, greedy_match


def gt_sequence(tio, label_refs, cfg, seq: str) -> pd.DataFrame:
    lab = tio.read_labels(cfg, seq)
    lab = lab[lab.type.isin(cfg["filter"]["classes"])].copy()
    lab["ok"] = tio.passes_filter(lab, cfg).to_numpy()
    refs = label_refs(cfg, seq)
    return lab.merge(refs[["track_id", "frame", "z_near", "ttc_near"]], on=["track_id", "frame"], how="left")


def seq_and_stride(video: str) -> tuple:
    """kitti_<seq>.mp4 -> (seq, 1); kitti_<seq>_s<N>.mp4 (app_fps_protocol_v1 amendment 1, every N-th KITTI frame) -> (seq, N)."""
    stem = Path(video).stem.replace("kitti_", "")
    seq, _, s = stem.partition("_s")
    return seq, int(s) if s else 1


def read_run(run: Path) -> dict:
    head = json.loads((run / "headless.json").read_text(encoding="utf-8")) if (run / "headless.json").is_file() else {}
    rj = json.loads((run / "run.json").read_text(encoding="utf-8"))
    rc = rj.get("settings", {}).get("run_config") or head.get("run_config") or {}
    seq, stride = seq_and_stride(head.get("video", ""))
    tr = pd.read_csv(run / "tracks.csv")
    return {"seq": seq, "stride": stride, "range": rc.get("range", "app"), "ttc": rc.get("ttc", "app"), "lead": rc.get("lead", "app"),
            "tracks": tr, "usb_powered": rj.get("settings", {}).get("usb_powered"), "dir": run.name}


def match_run(gt: pd.DataFrame, tr: pd.DataFrame, greedy_match, iou_min: float, fps: float) -> pd.DataFrame:
    """One row per phone track per frame, with the matched GT object's columns (NaN when unmatched)."""
    tr = tr.copy()
    tr["frame"] = np.rint(tr.video_ms * fps / 1000.0).astype(int)
    out = []
    g_by = {f: d for f, d in gt[gt.ok].groupby("frame")}
    for f, ph in tr.groupby("frame"):
        ph = ph.reset_index(drop=True)
        ph = ph.assign(gt_track=np.nan, gt_type=None, X=np.nan, z_near=np.nan, ttc_near=np.nan)
        g = g_by.get(f)
        if g is not None and len(ph):
            det_of, _ = greedy_match(g[["x1", "y1", "x2", "y2"]].to_numpy(), ph[["x1", "y1", "x2", "y2"]].to_numpy(), iou_min)
            for gi, di in enumerate(det_of):
                if di >= 0:
                    row = g.iloc[gi]
                    ph.loc[di, ["gt_track", "gt_type", "X", "z_near", "ttc_near"]] = \
                        [row.track_id, row.type, row.X, row.z_near, row.ttc_near]
        out.append(ph)
    return pd.concat(out, ignore_index=True) if out else tr.assign(gt_track=np.nan)


def gt_ttc_frames(gt: pd.DataFrame, max_ttc: float) -> int:
    return int(((gt.ok) & (gt.ttc_near > 0) & (gt.ttc_near <= max_ttc)).sum())


def warning_delays(rows: pd.DataFrame, warn: float, fps: float) -> dict:
    """Per GT object that reaches a warning in the corridor (ttc_near <= warn, |X| <= HALF_W): delay from its first GT warning frame
    to the first lead warning (level >= 1) of a phone track matched to it, in s (negative = early). An object never warned = missed."""
    gt_pos = (rows.ttc_near > 0) & (rows.ttc_near <= warn) & (rows.X.abs() <= HALF_W)
    delays, missed = [], 0
    for gid, g in rows[rows.gt_track.notna()].groupby("gt_track"):
        pos = g[gt_pos.loc[g.index]]
        if pos.empty:
            continue
        f0 = int(pos.frame.min())
        w = g[(g.is_lead == 1) & (g.level >= 1)]
        if w.empty:
            missed += 1
        else:
            delays.append((int(w.frame.min()) - f0) / fps)
    return {"n_events": len(delays) + missed, "missed": missed, "median_s": float(np.median(delays)) if delays else None,
            "p90_s": float(np.percentile(delays, 90)) if delays else None}


def metrics(rows: pd.DataFrame, n_gt_ttc: int, minutes: float, warn: float, max_ttc: float, fps: float = 10.0) -> dict:
    m = rows[rows.z_near.notna() & rows.range_m.notna() & (rows.z_near > 0)]
    rel = (m.range_m - m.z_near) / m.z_near
    dist = {"n": int(len(m)), "abs_rel": float(rel.abs().mean()) if len(m) else None,
            "delta10": float((rel.abs() < 0.1).mean()) if len(m) else None, "bias": float(rel.mean()) if len(m) else None,
            "by_class": {c: float(rel[m.gt_type == c].abs().mean()) for c in sorted(m.gt_type.dropna().unique())},
            "by_bin": {f"{lo}-{hi}": float(rel[(m.z_near >= lo) & (m.z_near < hi)].abs().mean())
                       if ((m.z_near >= lo) & (m.z_near < hi)).any() else None for lo, hi in BINS}}
    t = rows[(rows.ttc_near > 0) & (rows.ttc_near <= max_ttc) & rows.ttc_s.notna()]
    err = (t.ttc_s - t.ttc_near).abs()
    ttc = {"n": int(len(t)), "mae_s": float(err.mean()) if len(t) else None, "median_abs_s": float(err.median()) if len(t) else None,
           "coverage": float(len(t) / n_gt_ttc) if n_gt_ttc else None}
    # FCW of the lead only (spec: "FCW xe dẫn đầu trong hành lang"): a warning on a non-lead track is not an FCW
    lead = rows[rows.is_lead == 1]
    gt_pos_all = (rows.ttc_near > 0) & (rows.ttc_near <= warn) & (rows.X.abs() <= HALF_W)
    gt_pos = gt_pos_all[rows.X.abs() <= HALF_W]
    pr_lead = lead.level >= 1
    tp = int((pr_lead & gt_pos_all.loc[lead.index]).sum())
    n_gt = int(gt_pos.sum())
    false_edges, changes = 0, []
    for _, g in lead.sort_values("frame").groupby("track_id"):
        lv = g.level.to_numpy()
        on = np.r_[lv[0] >= 1, (lv[1:] >= 1) & (lv[:-1] < 1)] if len(lv) else np.array([], bool)
        false_edges += int((on & ~gt_pos_all.loc[g.index].to_numpy()).sum())
        changes.append(int((lv[1:] != lv[:-1]).sum()) if len(lv) > 1 else 0)
    fcw = {"tp": tp, "pred_pos": int(pr_lead.sum()), "gt_pos": n_gt,
           "precision": tp / int(pr_lead.sum()) if pr_lead.sum() else None, "recall": tp / n_gt if n_gt else None,
           "f1": 2 * tp / (int(pr_lead.sum()) + n_gt) if (int(pr_lead.sum()) + n_gt) else None,
           "false_warnings_per_min": false_edges / minutes if minutes else None,
           "level_changes_per_track": float(np.mean(changes)) if changes else None}
    if "gt_track" in rows:
        fcw["first_warning_delay"] = warning_delays(rows, warn, fps)
    return {"distance": dist, "ttc": ttc, "fcw": fcw}


def main_metric(res: dict, kind: str):
    return res["distance"]["abs_rel"] if kind == "range" else res["ttc"]["mae_s"] if kind == "ttc" else res["fcw"]["f1"]


def seq_sums(rows: pd.DataFrame, max_ttc: float) -> dict:
    """Per-sequence sums of the two main metrics (AbsRel = sum|rel| / n, TTC MAE = sum|err| / n), pooled exactly like metrics()."""
    m = rows[rows.z_near.notna() & rows.range_m.notna() & (rows.z_near > 0)]
    t = rows[(rows.ttc_near > 0) & (rows.ttc_near <= max_ttc) & rows.ttc_s.notna()]
    f = metrics(rows, 0, 0.0, warn=2.7, max_ttc=max_ttc)["fcw"]
    return {"range": (float(((m.range_m - m.z_near) / m.z_near).abs().sum()), len(m)),
            "ttc": (float((t.ttc_s - t.ttc_near).abs().sum()), len(t)),
            "fcw": (2.0 * f["tp"], f["pred_pos"] + f["gt_pos"])}   # F1 = 2 TP / (pred + GT), pooled


def bootstrap(per_seq: dict, base_seq: dict, max_ttc: float, kind: str) -> dict:
    """Paired bootstrap over the sequences shared with the baseline (2000 resamples, seed 17) of the pooled main metric
    (kind range: AbsRel, ttc: TTC MAE, fcw: FCW F1 of the lead; lower is better except fcw)."""
    seqs = sorted(set(per_seq) & set(base_seq))
    if not seqs:
        return {"n_seq": 0, "ci95": None, "diff_vs_base_ci95": None}
    v = np.array([seq_sums(per_seq[s], max_ttc)[kind] for s in seqs], float)
    b = np.array([seq_sums(base_seq[s], max_ttc)[kind] for s in seqs], float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(seqs), size=(N_BOOT, len(seqs)))
    with np.errstate(invalid="ignore", divide="ignore"):
        mv = v[idx, 0].sum(1) / v[idx, 1].sum(1)
        mb = b[idx, 0].sum(1) / b[idx, 1].sum(1)
    ok = np.isfinite(mv) & np.isfinite(mb)
    q = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else None  # noqa: E731
    return {"n_seq": len(seqs), "ci95": q(mv[ok]), "diff_vs_base_ci95": q((mv - mb)[ok])}


def decide(variants: dict, base_key: str, kind: str) -> dict:
    """Spec Q2 rule for the variants of one kind ('range' or 'ttc')."""
    base = variants[base_key]
    best, verdict = None, {}
    for k, v in variants.items():
        if k == base_key or v["kind"] != kind:
            continue
        ci = v["boot"][kind]["diff_vs_base_ci95"]
        better = ci is not None and ci[1] < 0
        r, rb = v["metrics"]["fcw"]["recall"], base["metrics"]["fcw"]["recall"]
        recall_ok = rb is None or (r is not None and r >= 0.9 * rb)
        verdict[k] = {"ci_entirely_better": better, "fcw_recall_ok": recall_ok, "replaces_base": better and recall_ok}
        if better and recall_ok and (best is None or main_metric(v["metrics"], kind) < main_metric(variants[best]["metrics"], kind)):
            best = k
    return {"verdict": verdict, "chosen": best or base_key, "note": None if best else "chưa phân biệt (no variant passed)"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True, help="folder with one sub-folder per pulled run")
    ap.add_argument("--dtt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", default="range=app,ttc=app,lead=app", help="baseline variant key (v2: range=v2m,ttc=ekf_h,lead=app)")
    a = ap.parse_args()
    tio, label_refs, greedy_match = load_dtt(a.dtt)
    cfg = tio.load_config()
    t = cfg["ttc"]
    runs = [read_run(r) for r in sorted(a.runs.iterdir()) if (r / "tracks.csv").is_file()]
    gt_cache, gt_n, minutes = {}, {}, {}
    by_var = {}
    for r in runs:
        s = r["seq"]
        if s not in gt_cache:
            gt_cache[s] = gt_sequence(tio, label_refs, cfg, s)
            gt_n[s] = gt_ttc_frames(gt_cache[s], t["max_ttc_s"])
            minutes[s] = (gt_cache[s].frame.max() + 1) / t["fps"] / 60.0
        rows = match_run(gt_cache[s], r["tracks"], greedy_match, cfg["yolo"]["match_iou"], t["fps"])
        by_var.setdefault((r["range"], r["ttc"], r["lead"], r["stride"]), {})[s] = rows
    variants = {}
    base_key = a.base
    bk = dict(kv.split("=") for kv in base_key.split(","))
    base_rows = by_var.get((bk["range"], bk["ttc"], bk.get("lead", "app"), int(bk.get("stride", 1))), {})
    for (rg, tt, ld, st), per_seq in sorted(by_var.items()):
        key = f"range={rg},ttc={tt},lead={ld}" + (f",stride={st}" if st > 1 else "")
        rows = pd.concat([d.assign(track_id=d.track_id.astype(str) + "_" + s) for s, d in per_seq.items()], ignore_index=True)
        kind = "range" if rg != "app" and tt == "app" else ("ttc" if tt != "app" and rg == "app" else "combo")
        m = metrics(rows, sum(gt_n[s] for s in per_seq), sum(minutes[s] for s in per_seq), t["warn_s"], t["max_ttc_s"], fps=t["fps"])
        boot = {k: bootstrap(per_seq, base_rows, t["max_ttc_s"], k) for k in ("range", "ttc", "fcw")} \
            if base_rows and key != base_key else None
        variants[key] = {"kind": kind if key != base_key else "base", "sequences": sorted(per_seq), "metrics": m, "boot": boot}
    out = {"version": "kitti_replay_score_v1", "dtt_config": {"match_iou": cfg["yolo"]["match_iou"], **{k: t[k] for k in ("fps", "warn_s", "max_ttc_s")}},
           "corridor_half_width_m": HALF_W, "bootstrap": {"n": N_BOOT, "seed": SEED, "unit": "sequence"},
           "runs": [{"dir": r["dir"], "seq": r["seq"], "range": r["range"], "ttc": r["ttc"], "usb_powered": r["usb_powered"]} for r in runs],
           "variants": variants}
    if base_key in variants:
        out["decision_range"] = decide(variants, base_key, "range")
        out["decision_ttc"] = decide(variants, base_key, "ttc")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=lambda o: None), encoding="utf-8")
    print(json.dumps({k: {"abs_rel": v["metrics"]["distance"]["abs_rel"], "ttc_mae": v["metrics"]["ttc"]["mae_s"],
                          "recall": v["metrics"]["fcw"]["recall"]} for k, v in variants.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
