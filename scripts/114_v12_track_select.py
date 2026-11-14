"""v12 D5, T3, T4 (and the sequence version of D3): parameter selection on KITTI Tracking DEV sequences ONLY.

  PY=/d/adas_work/.venv/Scripts/python.exe
  $PY scripts/114_v12_track_select.py --select-run outputs/<utc>_v12_select_depth
Data: Tracking DEV sequences (cfg v8.kf.dev_sequences); EVAL sequences are used for nothing but the label-free camera self-calibration of the
ground cue (as v11 did). Tracks = the pipeline's D1 + ByteTrack cache (D1 .pt weights == d1_rfs_960.onnx source weights, sha256 in the
cache meta). GT = near-face distance / TTC of the matched GT rows (E1-near run, as scripts/75, 80, 95). Depth GT for D5 = z_near.
Leakage: depth-side results are also reported on leakage-free tracks (dHash manifest of v11, protocols/v11_manifests/ttc_depth_leakage.json),
selection of the depth-side parameters uses the leakage-free tracks.
Rules (declared before the run): D3 temporal window = lowest AbsRel(z_near) of the D3 rung; D5 (kappa, floor) = lowest AbsRel(z_near) of the
filtered depth; T3 = lowest MiD among the configs whose hysteresis warning onset delay <= EKF-h + 0.2 s and false events / h <= EKF-h (v10 rule);
T4 (kappa, floor) = lowest MiD on leakage-free DEV tracks (v11 rule); ties within 0.0005 AbsRel go to the first grid entry."""

import argparse
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, root
from dtt.v11 import baselines as B
from dtt.v12 import horizon as HZ
from dtt.v12 import klt_scale as KS
from dtt.v12 import ladder as LD

CACHE = PROJECT_DIR / "outputs" / "_cache_v12"
N_BOOT, SEED = 2000, 17
TIE = 0.0005
HZ_WINDOWS = [1, 5, 9, 15]  # D3 temporal median window (frames); 1 = no temporal filter
HZ_MAX_AGE = 15
D5_GRID = dict(kappa=[0.3, 1.0, 3.0, 10.0], floor=[0.01, 0.03, 0.1, 0.3, 1.0])
T3_GRID = dict(
    sigma_scale=[0.5, 1.0, 2.0, 4.0, 8.0],
    sigma_floor=[0.004, 0.01, 0.02, 0.04],
    gaps=[[1], [1, 2]],
)  # = cfg v10.cue grids, sigma_scale extended by 8.0 because 4.0 (the old edge) won in the first DEV run
T4_GRID = dict(kappa=[0.3, 1.0, 3.0, 10.0], floor=[0.01, 0.03, 0.1, 0.3, 1.0])
ONSET_SLACK_S = 0.2


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


S95 = _load("script_95", "95_v11_ttc_depth.py")
M80, v8 = S95.M80, S95.v8
M91 = S95.M91


def jd(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def dump(p, o):
    Path(p).write_text(
        json.dumps(o, indent=1, default=jd, allow_nan=True), encoding="utf-8"
    )


# ------------------------------------------------------------------ tracking data
def load_lanes():
    out = {}
    for line in open(CACHE / "tracking_lane.jsonl"):
        r = json.loads(line)
        s, f = r["key"].split("/")
        out[(s, int(f))] = [np.asarray(l, float) for l in r["lanes"]]
    return out


def horizon_series(seqs, lanes, calib, d3, window):
    """(seq, frame) -> filtered horizon row (NaN = fallback to cy) with the gate of d3 and a temporal median of `window` frames per sequence."""
    p = dict(
        HZ.DEFAULT, vp_lo=d3["vp_lo"], vp_hi=d3["vp_hi"], min_quality=d3["min_quality"]
    )
    hz, stats = {}, {}
    for s in seqs:
        W, H = calib[s]["W"], calib[s]["H"]
        tr = HZ.HorizonTracker(window=window, max_age=HZ_MAX_AGE)
        frames = sorted(f for (ss, f) in lanes if ss == s)
        nvalid = 0
        for f in frames:
            r = HZ.vp_row(lanes[(s, f)], W, H, p)
            nvalid += bool(r["ok"])
            hz[(s, f)] = tr.update(r["y_vp"] if r["ok"] else None)
        stats[s] = dict(
            frames=len(frames),
            frames_with_valid_vp=nvalid / max(len(frames), 1),
            fallback_rate_after_filter=tr.fallback_rate,
        )
    return hz, stats


def rows_with_geometry(trk: pd.DataFrame, seq, calib, hz):
    c = calib[seq]
    b = trk.copy()
    b = b.assign(
        fx=c["fx"], fy=c["fy"], cx=c["cx"], cy=c["cy"], img_w=c["W"], img_h=c["H"]
    )
    b["horizon_row"] = [hz.get((seq, int(f)), np.nan) for f in b.frame]
    return b


def build_det_table(seqs, calib, hz):
    """Label-free ONNX D1 detections of the sequences (cached by scripts/110) with intrinsics + horizon, for the camera self-calibration."""
    d = pd.read_csv(CACHE / "tracking_det.csv")
    d[["seq", "frame"]] = d.key.str.split("/", expand=True)
    d["frame"] = d.frame.astype(int)
    d = d[d.seq.isin(seqs)].reset_index(drop=True)
    for k in ("fx", "fy", "cx", "cy"):
        d[k] = d.seq.map({s: calib[s][k] for s in seqs})
    d["img_w"], d["img_h"] = (
        d.seq.map({s: calib[s]["W"] for s in seqs}),
        d.seq.map({s: calib[s]["H"] for s in seqs}),
    )
    d["horizon_row"] = [hz.get((s, int(f)), np.nan) for s, f in zip(d.seq, d.frame)]
    return d


def adapt_params(P, det):
    """Label-free adaptation to the Tracking cameras: train-fitted offsets where the camera exists in the Object train fit, else
    self-calibrated from the detections of that camera (guard: >= MIN_DETS_PER_CAMERA usable detections, else 0)."""
    Q = LD.self_calibrate(P, det)
    for m in Q["modes"]:
        Q["modes"][m]["offsets"].update(P["modes"][m]["offsets"])
    return Q


def abs_rel(p, g):
    m = np.isfinite(p) & (p > 0) & np.isfinite(g) & (g > 0)
    return float(np.mean(np.abs(p[m] - g[m]) / g[m])) if m.any() else float("nan")


def pick(scores):
    best = int(np.argmin(scores))
    return next(i for i, s in enumerate(scores) if s <= scores[best] + TIE)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select-run", required=True)
    a = ap.parse_args()
    t0 = time.time()
    cfg = load_config()
    kf, tcfg = cfg["v8"]["kf"], cfg["ttc"]
    dt = 1.0 / tcfg["fps"]
    dev, ev = kf["dev_sequences"], kf["eval_sequences"]
    allseq = dev + ev
    sel = json.loads((Path(a.select_run) / "results.json").read_text())
    P = json.loads((Path(a.select_run) / "ladder_params.json").read_text())
    d3 = sel["D3_selected"]
    run = out_dir(cfg, "v12_select_track")
    res = dict(
        select_run=str(a.select_run),
        dev_sequences=dev,
        d3=d3,
        d4=sel["D4_selected"],
        d4_horizon=sel["D4_horizon_source"],
        base_rung=sel["base_for_L2"],
    )

    calib = {}
    for s in allseq:
        c = S95.tracking_calib(s)
        W, H = v8.img_wh(s)
        calib[s] = dict(c, W=W, H=H)
    lanes = load_lanes()
    near = S95.near_table(dev)
    leak = json.loads(S95.LEAK_MANIFEST.read_text())
    excl = S95.expand(
        {(s, f) for s, fl in leak["matched_tracking_frames"].items() for f in fl}
    )
    ekf_p = S95.ekf_params(cfg)
    res["ekf_params"] = {k: ekf_p[k] for k in ("sigma_e", "sigma_a")}

    # ---- D3 temporal window (sequence version of D3), sweep on DEV, AbsRel(z_near) of the D3 rung
    trk = {s: S95.yolo_boxes(s) for s in allseq}
    tabs_by_window, d3_rows = {}, []
    for w in HZ_WINDOWS:
        hz, hstats = horizon_series(allseq, lanes, calib, d3, w)
        det = build_det_table(allseq, calib, hz)
        Q = adapt_params(P, det)
        b = pd.concat(
            [rows_with_geometry(trk[s], s, calib, hz) for s in dev], ignore_index=True
        )
        out = LD.depth_rungs(b, Q)
        t = b[["seq", "frame", "id"]].rename(columns={"id": "yolo_id"}).copy()
        for r, (z, sg) in out.items():
            t[f"z_{r}"], t[f"s_{r}"] = z, sg
        t = near[["seq", "frame", "track_id", "yolo_id", "z_near"]].merge(
            t, on=["seq", "frame", "yolo_id"], how="left"
        )
        bad = np.array([(s, f) in excl for s, f in zip(t.seq, t.frame)])
        t["leaky_track"] = (
            pd.Series(bad, index=t.index)
            .groupby([t.seq, t.track_id])
            .transform("any")
            .to_numpy()
        )
        tabs_by_window[w] = (t, Q, b, hstats)
        cl = t[~t.leaky_track]
        d3_rows.append(
            dict(
                window=w,
                abs_rel_D3_clean=abs_rel(cl.z_D3.to_numpy(), cl.z_near.to_numpy()),
                abs_rel_D3_all=abs_rel(t.z_D3.to_numpy(), t.z_near.to_numpy()),
                abs_rel_D2_clean=abs_rel(cl.z_D2.to_numpy(), cl.z_near.to_numpy()),
                frames_with_valid_vp=float(
                    np.mean(
                        [
                            v["frames_with_valid_vp"]
                            for s, v in hstats.items()
                            if s in dev
                        ]
                    )
                ),
                fallback_rate_after_filter=float(
                    np.mean(
                        [
                            v["fallback_rate_after_filter"]
                            for s, v in hstats.items()
                            if s in dev
                        ]
                    )
                ),
            )
        )
        print("D3 window", w, d3_rows[-1], flush=True)
    iw = pick([r["abs_rel_D3_clean"] for r in d3_rows])
    w_sel = HZ_WINDOWS[iw]
    res["D3_window_grid"], res["D3_window_selected"] = d3_rows, w_sel
    t, Q, b, hstats = tabs_by_window[w_sel]
    res["horizon_per_sequence"] = hstats
    # ---- per-rung depth table on DEV (descriptive) + paired D3-D2, D4-D3
    clean = t[~t.leaky_track].reset_index(drop=True)
    res["n_rows"] = dict(
        all=len(t),
        clean=len(clean),
        tracks_all=int(t.groupby(["seq", "track_id"]).ngroups),
        tracks_clean=int(clean.groupby(["seq", "track_id"]).ngroups),
    )
    clu = (clean.seq + "_" + clean.track_id.astype(str)).to_numpy()
    rung_tab, deltas = {}, {}
    for sub, tt in (("all", t), ("clean", clean)):
        for r in ("D0", "D1", "D2", "D3", "D4"):
            m = tt[f"z_{r}"].notna() & tt.z_near.gt(0)
            rung_tab[f"{r}|{sub}"] = dict(
                **B.point_metrics(tt[f"z_{r}"][m].to_numpy(), tt.z_near[m].to_numpy()),
            )
    cl_all = (t.seq + "_" + t.track_id.astype(str)).to_numpy()
    for prev, cur in (("D0", "D1"), ("D1", "D2"), ("D2", "D3"), ("D3", "D4"), ("D2", "D4")):
        m = (clean[f"z_{prev}"] > 0) & (clean[f"z_{cur}"] > 0) & (clean.z_near > 0)
        deltas[f"{cur}-{prev}|clean"] = dict(
            n=int(m.sum()),
            **B.paired_ci(
                clean[f"z_{cur}"][m].to_numpy(),
                clean[f"z_{prev}"][m].to_numpy(),
                clean.z_near[m].to_numpy(),
                clu[m.to_numpy()],
                N_BOOT,
                SEED,
                metrics=("abs_rel", "rmse"),
            ),
        )
    res["rungs_dev"], res["paired_deltas_dev_clean"] = rung_tab, deltas

    # ---- D5: per-track HybridEKF on ln Z with the D4 depth, grid on DEV (clean AbsRel)
    bq = b.assign(z_D4=np.nan, s_D4=np.nan)
    o4 = LD.depth_rungs(bq, Q, ("D4",))["D4"]
    bq["z_D4"], bq["s_D4"] = o4
    bq["z0"] = (
        bq.fy * bq.cls.map(P["H1"]).to_numpy(float) / (bq.y2 - bq.y1).clip(lower=1.0)
    )  # z_hint of the filters (V2-M, label-free)

    def run_d5(kappa, floor):
        zs = np.full(len(bq), np.nan)
        for (s, tid), g in bq.sort_values("frame").groupby(["seq", "id"]):
            f = LD.TrackDepth(ekf_p, kappa, floor, alpha_dt=dt)
            for i, r in zip(g.index, g.itertuples()):
                o = f.step(
                    r.frame * dt,
                    max(r.x2 - r.x1, 1.0),
                    max(r.y2 - r.y1, 1.0),
                    r.z0,
                    r.z_D4,
                    r.s_D4,
                )
                zs[i] = o["z"]
        return zs

    d5_rows, d5_z = [], {}
    keyt = near[["seq", "frame", "track_id", "yolo_id"]]
    for k_, f_ in itertools.product(D5_GRID["kappa"], D5_GRID["floor"]):
        z5 = run_d5(k_, f_)
        d5_z[(k_, f_)] = z5
        tt = near[["seq", "frame", "track_id", "yolo_id", "z_near"]].merge(
            bq[["seq", "frame", "id"]]
            .rename(columns={"id": "yolo_id"})
            .assign(z_D5=z5),
            on=["seq", "frame", "yolo_id"],
            how="left",
        )
        tt["leaky_track"] = t.leaky_track.to_numpy()
        c = tt[~tt.leaky_track]
        d5_rows.append(
            dict(
                kappa=k_,
                floor=f_,
                abs_rel_clean=abs_rel(c.z_D5.to_numpy(), c.z_near.to_numpy()),
                abs_rel_all=abs_rel(tt.z_D5.to_numpy(), tt.z_near.to_numpy()),
            )
        )
        print("D5", d5_rows[-1], flush=True)
    i5 = pick([r["abs_rel_clean"] for r in d5_rows])
    k5, f5 = d5_rows[i5]["kappa"], d5_rows[i5]["floor"]
    z5 = d5_z[(k5, f5)]
    t5 = near[["seq", "frame", "track_id", "yolo_id", "z_near"]].merge(
        bq[["seq", "frame", "id"]].rename(columns={"id": "yolo_id"}).assign(z_D5=z5),
        on=["seq", "frame", "yolo_id"],
        how="left",
    )
    t["z_D5"] = t5.z_D5.to_numpy()
    clean = t[~t.leaky_track].reset_index(drop=True)
    for sub, tt in (("all", t), ("clean", clean)):
        m = tt.z_D5.notna() & tt.z_near.gt(0)
        rung_tab[f"D5|{sub}"] = dict(
            **B.point_metrics(tt.z_D5[m].to_numpy(), tt.z_near[m].to_numpy()),
        )
    m = (clean.z_D5 > 0) & (clean.z_D4 > 0) & (clean.z_near > 0)
    deltas["D5-D4|clean"] = dict(
        n=int(m.sum()),
        **B.paired_ci(
            clean.z_D5[m].to_numpy(),
            clean.z_D4[m].to_numpy(),
            clean.z_near[m].to_numpy(),
            clu[m.to_numpy()],
            N_BOOT,
            SEED,
            metrics=("abs_rel", "rmse"),
        ),
    )
    res["D5_grid"], res["D5_selected"] = (
        d5_rows,
        dict(
            kappa=k5,
            floor=f5,
            **{k: v for k, v in d5_rows[i5].items() if k.startswith("abs")},
        ),
    )
    print(
        "D5 selected",
        res["D5_selected"],
        "D5-D4 clean",
        deltas["D5-D4|clean"]["abs_rel"],
        flush=True,
    )

    # ---- T3: KLT scale as 2nd measurement of MultiCueEKF
    kl = pd.read_csv(CACHE / "tracking_klt.csv", dtype={"seq": str})
    kl = kl[np.isfinite(kl.logtau) & np.isfinite(kl.sd) & kl.seq.isin(dev)]
    cue = {
        (r.seq, int(r.frame), int(r.id), int(r.k)): (float(r.logtau), float(r.sd))
        for r in kl.itertuples()
    }
    methods = M80.base_methods(ekf_p)
    for sc, fl, gp in itertools.product(
        T3_GRID["sigma_scale"], T3_GRID["sigma_floor"], T3_GRID["gaps"]
    ):
        methods[f"T3_s{sc}_f{fl}_k{''.join(map(str, gp))}"] = dict(
            kind="multi", p=ekf_p, cue="klt", sigma_scale=sc, sigma_floor=fl, gaps=gp
        )
    tabs, hours = M80.build(cfg, dev, methods, {"klt": cue})
    base_m = v8.metrics(tabs["EKF-h"], tcfg, kf, hours)
    t3_rows = {}
    for m, tab in tabs.items():
        r = v8.metrics(tab, tcfg, kf, hours)
        t3_rows[m] = dict(
            mid_mean=r["mid_mean"],
            n=r["n_approach"],
            coverage=r["coverage"],
            onset_delay_s=r["hyst"]["onset_delay_warning_median_s"],
            false_events_per_h=r["hyst"]["false_events_per_hour"],
            detected_windowed=r["hyst"]["detected_windowed"],
        )
    ref = t3_rows["EKF-h"]
    ok = {
        m: r
        for m, r in t3_rows.items()
        if m.startswith("T3_")
        and r["onset_delay_s"] is not None
        and r["onset_delay_s"] <= ref["onset_delay_s"] + ONSET_SLACK_S
        and r["false_events_per_h"] <= ref["false_events_per_h"]
    }
    best3 = (
        min(ok, key=lambda m: t3_rows[m]["mid_mean"])
        if ok
        else min(
            (m for m in t3_rows if m.startswith("T3_")),
            key=lambda m: t3_rows[m]["mid_mean"],
        )
    )
    res["T3_grid"], res["T3_selected"] = (
        t3_rows,
        dict(
            name=best3,
            constraint_satisfied=bool(ok),
            **methods[best3] | dict(p="ekf_params"),
        ),
    )
    res["T3_coverage_klt"] = dict(
        rows=int(len(kl)),
        share_ok_of_cache=float(
            np.isfinite(pd.read_csv(CACHE / "tracking_klt.csv").logtau).mean()
        ),
    )
    res["T3_vs_EKFh_paired"] = v8.paired_mid(tabs[best3], tabs["EKF-h"], cfg)
    res["T3_vs_P0_LS5_ref"] = {
        m: dict(mid_mean=v8.metrics(tabs[m], tcfg, kf, hours)["mid_mean"])
        for m in ("P0-box-ratio", "LS5", "EKF-h")
    }
    print(
        "T3 selected",
        best3,
        t3_rows[best3],
        "EKF-h",
        ref,
        "paired",
        res["T3_vs_EKFh_paired"],
        flush=True,
    )

    # ---- T4: HybridEKF with the D4 depth (sigma_d4) as depth measurement; v11 rule: lowest MiD on leakage-free DEV tracks
    hd = bq.assign(logz=np.log(bq.z_D4), sig=bq.s_D4)[
        ["seq", "frame", "id", "cls", "x1", "y1", "x2", "y2", "logz", "sig"]
    ]
    hyb = {
        f"H_k{k_}_f{f_}": dict(kappa=k_, floor=f_)
        for k_, f_ in itertools.product(T4_GRID["kappa"], T4_GRID["floor"])
    }
    specs = S95.specs_for(ekf_p, dt, hybrid=hyb)
    tabs4, hours4 = S95.build_tabs(hd, dev, specs, cfg, near, "yolo_id")
    ctabs4, chours4 = S95.clean_tabs(tabs4, excl, dev, tcfg)
    t4_rows = {}
    for m in specs:
        a_, na = S95.mid_mean_fast(tabs4[m], tcfg)
        c_, nc = S95.mid_mean_fast(ctabs4[m], tcfg)
        t4_rows[m] = dict(mid_all=a_, n_all=na, mid_clean=c_, n_clean=nc)
    best4 = min(
        (m for m in t4_rows if m != "EKF-h"), key=lambda m: t4_rows[m]["mid_clean"]
    )
    res["T4_grid"], res["T4_selected"] = t4_rows, dict(name=best4, **hyb[best4])
    res["T4_vs_EKFh_paired_all"] = v8.paired_mid(tabs4[best4], tabs4["EKF-h"], cfg)
    res["T4_vs_EKFh_paired_clean"] = v8.paired_mid(ctabs4[best4], ctabs4["EKF-h"], cfg)
    res["T4_hours"] = dict(all=hours4, clean=chours4)
    print(
        "T4 selected",
        res["T4_selected"],
        t4_rows[best4],
        "EKF-h",
        t4_rows["EKF-h"],
        "paired clean",
        res["T4_vs_EKFh_paired_clean"],
        flush=True,
    )

    # ---- latency (1 thread CPU, images pre-loaded): KLT per object, ladder per object (batch / single row), D5 step, horizon per frame
    cv2.setNumThreads(1)
    res["latency_ms"] = latency(cfg, dev, trk, calib, Q, P, ekf_p, k5, f5, d3, lanes)
    res["wall_s"] = round(time.time() - t0, 1)
    dump(run / "results.json", res)
    print("wrote", run, "wall_s", res["wall_s"])


def latency(cfg, dev, trk, calib, Q, P, ekf_p, k5, f5, d3, lanes, n=400):
    rng = np.random.RandomState(0)
    s = dev[0]
    d = trk[s]
    img_dir = root() / v8.TRACKING / "image_02" / s
    box = {
        (int(r.frame), int(r.yolo_id)): (r.x1, r.y1, r.x2, r.y2)
        for r in d.rename(columns={"id": "yolo_id"}).itertuples()
    }
    pairs = [(f, i) for (f, i) in box if (f - 1, i) in box]
    pick_ = [
        pairs[j] for j in rng.choice(len(pairs), min(n, len(pairs)), replace=False)
    ]
    need = {f for f, _ in pick_} | {f - 1 for f, _ in pick_}
    gray = {
        f: cv2.cvtColor(cv2.imread(str(img_dir / f"{f:06d}.png")), cv2.COLOR_BGR2GRAY)
        for f in need
    }
    for f, i in pick_[:20]:
        KS.klt_scale(gray[f - 1], gray[f], box[(f - 1, i)])
    t = []
    for f, i in pick_:
        t0 = time.perf_counter()
        KS.klt_scale(gray[f - 1], gray[f], box[(f - 1, i)])
        t.append((time.perf_counter() - t0) * 1e3)
    out = dict(
        klt_per_object=dict(
            mean=float(np.mean(t)),
            median=float(np.median(t)),
            p95=float(np.percentile(t, 95)),
            n=len(t),
            note="one KLT scale (gap 1), images already in memory, OpenCV 1 thread",
        )
    )
    c = calib[s]
    b = (
        d.assign(
            fx=c["fx"],
            fy=c["fy"],
            cx=c["cx"],
            cy=c["cy"],
            img_w=c["W"],
            img_h=c["H"],
            horizon_row=np.nan,
        )
        .iloc[:2000]
        .reset_index(drop=True)
    )
    LD.depth_rungs(b.iloc[:50], Q)
    t0 = time.perf_counter()
    LD.depth_rungs(b, Q)
    batch = (time.perf_counter() - t0) * 1e3 / len(b)
    t0 = time.perf_counter()
    for j in range(200):
        LD.depth_rungs(b.iloc[j : j + 1], Q)
    single = (time.perf_counter() - t0) * 1e3 / 200
    out["ladder_D0_D4_per_object"] = dict(
        batch_amortised_ms=batch,
        single_row_pandas_call_ms=single,
        note="numpy / pandas implementation; a phone port is plain floats (cf. dtt.v6.fuc_one)",
    )
    f = LD.TrackDepth(ekf_p, k5, f5)
    t0 = time.perf_counter()
    for j in range(2000):
        f.step(j * 0.1, 80.0, 60.0 + 0.01 * j, 20.0, 20.0, 0.1)
    out["D5_step"] = dict(ms=(time.perf_counter() - t0) * 1e3 / 2000)
    p = dict(
        HZ.DEFAULT, vp_lo=d3["vp_lo"], vp_hi=d3["vp_hi"], min_quality=d3["min_quality"]
    )
    fr = [lanes[k] for k in list(lanes)[:300]]
    t0 = time.perf_counter()
    for ln in fr:
        HZ.vp_row(ln, c["W"], c["H"], p)
    out["D3_vp_per_frame"] = dict(
        ms=(time.perf_counter() - t0) * 1e3 / len(fr),
        note="line fits + intersection only; CLRNet itself already runs for the lane module",
    )
    return out


if __name__ == "__main__":
    main()
