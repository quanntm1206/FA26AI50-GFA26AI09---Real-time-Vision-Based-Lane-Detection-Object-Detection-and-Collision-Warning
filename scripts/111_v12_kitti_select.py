"""v12 part B, depth rungs D0-D4: parameter selection on KITTI Object TRAIN only (5-fold dHash-cluster CV, out-of-fold predictions).

  PY=/d/adas_work/.venv/Scripts/python.exe
  $PY scripts/111_v12_kitti_select.py --stage depth       # D3 gate grid, D4 grid, per-rung out-of-fold table, paired deltas -> outputs/<utc>_v12_select_depth/

Data rules: only rows with split == 'train' of protocols/split_3dop are ever kept (val labels are dropped right after loading); the
detector is D1 (cached by scripts/110), lanes are CLRNet-R18 (cached by scripts/110). GT columns: z_near (nearest face, primary:
acceptance rule) and df_exact (DistFormer / LiDAR protocol). Population = head population of step 2 (df_exact > 0, 6 prior classes, no
truncation / occlusion filter) with z_near > 0.5. Fitting population of priors / cues = scripts/91 fit_population (project filter).
Selection rule (declared before looking at results): lowest pooled out-of-fold AbsRel (z_near, GT boxes); ties within TIE (0.0005)
go to the earlier grid entry (simpler / closer to the previous rung)."""

import argparse
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, path_of
from dtt.kitti_io import image_size, read_calib
from dtt.v11 import baselines as B
from dtt.v11 import head as HD
from dtt.v6 import match_dets
from dtt.v12 import horizon as HZ
from dtt.v12 import ladder as LD
from dtt.v12 import truncation as TR

CACHE = PROJECT_DIR / "outputs" / "_cache_v12"
N_BOOT, SEED = 2000, 17  # protocol: cluster bootstrap seed 17, 2000 resamples
CV_K, CV_SEED = 5, 17  # as step 2 (scripts/93)
TIE = 0.0005  # B5: tie margin on AbsRel (config v6.tie_margin)
GT_COLS = ("z_near", "df_exact")
D3_GRID = [  # (name, bias_correct, vp_lo, vp_hi, min_quality) - gate band as Quan's ego_geometry (0.25-0.65) or a tighter band
    dict(
        name="raw_band25_65",
        bias_correct=False,
        vp_lo=0.25,
        vp_hi=0.65,
        min_quality=0.2,
    ),
    dict(
        name="biasc_band25_65",
        bias_correct=True,
        vp_lo=0.25,
        vp_hi=0.65,
        min_quality=0.2,
    ),
    dict(
        name="raw_band35_55",
        bias_correct=False,
        vp_lo=0.35,
        vp_hi=0.55,
        min_quality=0.2,
    ),
    dict(
        name="biasc_band35_55",
        bias_correct=True,
        vp_lo=0.35,
        vp_hi=0.55,
        min_quality=0.2,
    ),
]
D4_GRID = [
    dict(margin_px=m, infl_h=ih, use_width=uw, infl_w=3.0, recal=rc)
    for m in (2.0, 5.0, 10.0)
    for (ih, uw, rc) in (
        (1.0, False, False),  # only the ground cue is dropped at a bottom contact (D3 + trunc. validity of the ground cue)
        (3.0, False, False),
        (10.0, False, False),
        (float("inf"), False, False),
        (3.0, True, False),  # + width cue for cut heights
        (float("inf"), True, False),
        (1.0, False, True),  # own bias / sigma(Z) of the cut / side height cue (fitted on all truncation levels)
        (1.0, True, True),
    )
]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


M91 = _load("script_91", "91_v11_baselines.py")
T93 = _load("script_93", "93_v11_head_train.py")


def jd(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def dump(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=1, default=jd, allow_nan=True), encoding="utf-8"
    )


# ------------------------------------------------------------------ data (TRAIN only)
def load_world(need_lanes=True):
    """dict with cfg, train objects df (split == 'train' ONLY), head population pop, folds, D1 detections, per-frame table, lanes."""
    S = T93.setup(need_fit=False)
    cfg = S["cfg"]
    df = S["df"][S["df"].split == "train"].reset_index(drop=True)
    train_frames = S["ids"]["train"]
    obj_dir = S["obj_dir"]
    rows = []
    for f in train_frames:
        c = read_calib(obj_dir / "calib" / f"{f}.txt")
        w, h = image_size(obj_dir / "image_2" / f"{f}.png")
        rows.append(
            dict(
                frame=f,
                fx=c["fx"],
                fy=c["fy"],
                cx=c["cx"],
                cy=c["cy"],
                img_w=w,
                img_h=h,
            )
        )
    ft = pd.DataFrame(rows).set_index("frame")
    d = pd.read_csv(CACHE / "object_det.csv", dtype={"key": str}).rename(
        columns={"key": "frame"}
    )
    det = d[d.frame.isin(set(train_frames))].reset_index(
        drop=True
    )  # val detections are cached but never loaded here
    pop = T93.head_pop(df)
    pop = pop[pop.z_near > 0.5].reset_index(drop=True)
    clusters = pop.frame.map(S["cl"]["train"]).to_numpy()
    fold = HD.cluster_folds(clusters, CV_K, CV_SEED)
    fold_of_cluster = dict(zip(clusters, fold))
    df["fold"] = (
        df.frame.map(S["cl"]["train"]).map(fold_of_cluster).fillna(-1).astype(int)
    )  # -1: cluster not in pop, always training
    lanes = {}
    if need_lanes:
        for line in open(CACHE / "object_lane.jsonl"):
            r = json.loads(line)
            if r["key"] in ft.index:
                lanes[r["key"]] = [np.asarray(l, float) for l in r["lanes"]]
    return dict(
        S=S,
        cfg=cfg,
        df=df,
        pop=pop,
        fold=fold,
        clusters=clusters,
        ft=ft,
        det=det,
        lanes=lanes,
        train_frames=train_frames,
    )


def horizon_frames(W, d3):
    """DataFrame (index frame) of the lane VP per frame with the gate of grid entry d3: y_vp (NaN = gate failed), reason."""
    p = dict(
        HZ.DEFAULT, vp_lo=d3["vp_lo"], vp_hi=d3["vp_hi"], min_quality=d3["min_quality"]
    )
    rec = []
    for f, row in W["ft"].iterrows():
        r = HZ.vp_row(W["lanes"].get(f, []), row.img_w, row.img_h, p)
        rec.append(
            dict(
                frame=f,
                y_vp=r["y_vp"] if r["ok"] else np.nan,
                ok=r["ok"],
                reason=r["reason"],
            )
        )
    return pd.DataFrame(rec).set_index("frame")


def gt_box_rows(pop: pd.DataFrame, hz: pd.DataFrame) -> pd.DataFrame:
    b = pop[
        ["frame", "x1", "y1", "x2", "y2", "fx", "fy", "cx", "cy", "img_w", "img_h"]
    ].copy()
    b["cls"] = pop.type.to_numpy()
    b["horizon_row"] = pop.frame.map(hz.y_vp).to_numpy()
    return b


def yolo_box_rows(mt: pd.DataFrame, hz: pd.DataFrame) -> pd.DataFrame:
    """rows of match_dets output with a matched D1 detection -> box rows with the detection box / class."""
    m = mt[mt.matched]
    b = pd.DataFrame(
        dict(
            frame=m.frame.to_numpy(),
            x1=m.yx1.to_numpy(float),
            y1=m.yy1.to_numpy(float),
            x2=m.yx2.to_numpy(float),
            y2=m.yy2.to_numpy(float),
        )
    )
    for c in ("fx", "fy", "cx", "cy", "img_w", "img_h"):
        b[c] = m[c].to_numpy(float)
    b["cls"] = m.ycls.to_numpy()
    b["horizon_row"] = m.frame.map(hz.y_vp).to_numpy()
    return b, m.index.to_numpy()


# ------------------------------------------------------------------ per-fold fit and prediction
def fit_fold(W, hz, k, d3, d4, d4_horizon="lane"):
    """Ladder parameters fitted on the folds != k of TRAIN (k = -1: all of TRAIN). Match / detection tables are cached per fold."""
    cfg, df = W["cfg"], W["df"]
    cache = W.setdefault("_fit_cache", {})
    if k not in cache:
        trf = df[df.fold != k].reset_index(drop=True)
        frames_f = set(trf.frame)
        pop_f = M91.fit_population(trf, cfg, "near")
        det_f = W["det"][W["det"].frame.isin(frames_f)].reset_index(drop=True)
        for c in ("fx", "fy", "cx", "cy", "img_w", "img_h"):
            det_f[c] = det_f.frame.map(W["ft"][c]).to_numpy()
        mt = match_dets(pop_f, det_f, cfg["yolo"]["match_iou"])
        pa = T93.head_pop(trf)
        pa = pa[pa.z_near > 0.5].reset_index(drop=True)  # all truncation levels: groups of truncated boxes (D4 recal / width)
        mta = match_dets(pa, det_f, cfg["yolo"]["match_iou"])
        cache[k] = (frames_f, pop_f, det_f, mt, mta)
    frames_f, pop_f, det_f, mt, mta = cache[k]
    det_h = det_f.assign(horizon_row=det_f.frame.map(hz.y_vp).to_numpy())
    yb, idx = yolo_box_rows(mt, hz)
    yb["z_ref"] = mt.z_near.to_numpy(float)[mt.matched.to_numpy()]
    fr = W["ft"].loc[sorted(frames_f)].copy()
    fr["horizon_row"] = fr.index.map(hz.y_vp)
    ya, _ = yolo_box_rows(mta, hz)
    ya["z_ref"] = mta.z_near.to_numpy(float)[mta.matched.to_numpy()]
    P = LD.fit_params(pop_f, yb, det_h, cfg, d3, d4, frames=fr, d4_horizon=d4_horizon, ybox_all=ya)
    return P, dict(n_pop_fit=len(pop_f), n_cue_fit=len(yb), n_det=len(det_f))


def oof_predictions(W, hz, d3, d4, rungs, d4_horizon="lane", with_yolo=True):
    """Out-of-fold depth of every pop row for `rungs`: dict rung -> dict(gt=(z,sigma), yolo=(z,sigma) with NaN where unmatched)."""
    pop, cfg = W["pop"], W["cfg"]
    bgt = gt_box_rows(pop, hz)
    N = len(pop)
    out = {
        r: dict(
            gt=np.full(N, np.nan),
            gts=np.full(N, np.nan),
            yolo=np.full(N, np.nan),
            ys=np.full(N, np.nan),
        )
        for r in rungs
    }
    info = []
    for k in range(CV_K):
        P, meta = fit_fold(W, hz, k, d3, d4, d4_horizon)
        ho = np.nonzero(W["fold"] == k)[0]
        res = LD.depth_rungs(bgt.iloc[ho], P, rungs)
        for r in rungs:
            out[r]["gt"][ho], out[r]["gts"][ho] = res[r]
        if with_yolo:
            ph = pop.iloc[ho].reset_index(drop=True)
            ek = ("ev", k)
            if ek not in W["_fit_cache"]:
                dv = W["det"][W["det"].frame.isin(set(ph.frame))].reset_index(drop=True)
                W["_fit_cache"][ek] = match_dets(ph, dv, cfg["yolo"]["match_iou"])
            mt = W["_fit_cache"][ek]
            yb, idx = yolo_box_rows(mt, hz)
            if len(yb):
                resy = LD.depth_rungs(yb, P, rungs)
                for r in rungs:
                    out[r]["yolo"][ho[idx]], out[r]["ys"][ho[idx]] = resy[r]
        info.append(meta)
    return out, info


# ------------------------------------------------------------------ metrics
def score(pred, W, gt_col, subset=None):
    pop = W["pop"]
    g = pop[gt_col].to_numpy(float)
    m = np.isfinite(pred) & (pred > 0) & np.isfinite(g) & (g > 0)
    if subset is not None:
        m &= subset
    return (
        m,
        B.point_metrics(pred[m], g[m]),
        B.cluster_ci(pred[m], g[m], W["clusters"][m], N_BOOT, SEED),
    )


def abs_rel_pooled(pred, W, gt_col="z_near"):
    g = W["pop"][gt_col].to_numpy(float)
    m = np.isfinite(pred) & (pred > 0)
    return float(np.mean(np.abs(pred[m] - g[m]) / g[m]))


def pick(entries, scores):
    """index of the lowest score; an earlier entry wins within TIE."""
    best = int(np.argmin(scores))
    for i in range(len(scores)):
        if scores[i] <= scores[best] + TIE:
            return i
    return best


def stage_depth(W, a):
    t0 = time.time()
    cfg = W["cfg"]
    pop = W["pop"]
    run = out_dir(cfg, "v12_select_depth")
    res = dict(
        n_train_frames=len(W["train_frames"]),
        n_pop=len(pop),
        n_pop_by_class=pop.type.value_counts().to_dict(),
        n_clusters=int(len(np.unique(W["clusters"]))),
        fold_sizes=np.bincount(W["fold"]).tolist(),
        detector="D1 YOLOv8s ONNX (cached, scripts/110)",
        det_class_map=json.loads((CACHE / "object_det_meta.json").read_text())[
            "class_map"
        ],
        lane_model="CLRNet-R18 ONNX (cached, scripts/110)",
    )
    d4_default = D4_GRID[1]  # margin 5, infl_h 3, no width: neutral starting point for the D3 comparison (D3 does not use D4)
    # ---- D2 reference + D3 grid (D3 = D2 with the lane horizon)
    hz_none = pd.DataFrame(dict(y_vp=np.nan), index=W["ft"].index)
    base = dict(
        name="none", bias_correct=False, vp_lo=0.25, vp_hi=0.65, min_quality=0.2
    )
    pr, _ = oof_predictions(
        W, hz_none, base, d4_default, ["D0", "D1", "D2"], with_yolo=False
    )
    res["D0_D1_D2"] = {
        r: dict(abs_rel_z_near=abs_rel_pooled(pr[r]["gt"], W)) for r in pr
    }
    print(
        "D0/D1/D2 AbsRel z_near",
        {r: round(v["abs_rel_z_near"], 4) for r, v in res["D0_D1_D2"].items()},
        flush=True,
    )
    d3_rows, hz_by = [], {}
    for g in D3_GRID:
        hz = horizon_frames(W, g)
        hz_by[g["name"]] = hz
        po, _ = oof_predictions(W, hz, g, d4_default, ["D3"], with_yolo=False)
        ar = abs_rel_pooled(po["D3"]["gt"], W)
        d3_rows.append(
            dict(
                cfg=g,
                abs_rel_z_near=ar,
                abs_rel_df_exact=abs_rel_pooled(po["D3"]["gt"], W, "df_exact"),
                frames_with_vp=float(hz.ok.mean()),
                reasons=hz.reason.value_counts().to_dict(),
        mad_vp_minus_cy_px=float(1.4826*np.nanmedian(np.abs(hz.y_vp.reindex(W['ft'].index) - W['ft'].cy - np.nanmedian(hz.y_vp.reindex(W['ft'].index) - W['ft'].cy)))),
            )
        )
        print(
            "D3",
            g["name"],
            round(ar, 4),
            "vp ok frames",
            round(float(hz.ok.mean()), 3),
            flush=True,
        )
    i3 = pick(D3_GRID, [r["abs_rel_z_near"] for r in d3_rows])
    d3 = D3_GRID[i3]
    hz = hz_by[d3["name"]]
    res["D3_grid"] = d3_rows
    res["D3_selected"] = d3
    d3_helps = (
        d3_rows[i3]["abs_rel_z_near"] < res["D0_D1_D2"]["D2"]["abs_rel_z_near"] - TIE
    )
    res["D3_better_than_D2_by_more_than_tie"] = bool(d3_helps)
    d4_hor = "lane" if d3_helps else "cy"
    res["D4_horizon_source"] = d4_hor
    # ---- D4 grid
    d4_rows = []
    for g4 in D4_GRID:
        po, _ = oof_predictions(W, hz, d3, g4, ["D4"], d4_horizon=d4_hor, with_yolo=False)
        ar = abs_rel_pooled(po["D4"]["gt"], W)
        d4_rows.append(dict(cfg=g4, abs_rel_z_near=ar, abs_rel_df_exact=abs_rel_pooled(po["D4"]["gt"], W, "df_exact")))
        print("D4", g4, round(ar, 4), flush=True)
    i4 = pick(D4_GRID, [r["abs_rel_z_near"] for r in d4_rows])
    d4 = D4_GRID[i4]
    res["D4_grid"] = d4_rows
    res["D4_selected"] = d4
    # ---- final per-rung table with the selected configs (out-of-fold, GT boxes and D1 boxes)
    rungs = ["D0", "D1", "D2", "D3", "D4"]
    po, info = oof_predictions(W, hz, d3, d4, rungs, d4_horizon=d4_hor)
    tbl = {}
    for box in ("gt", "yolo"):
        for gt in GT_COLS:
            for r in rungs:
                m, pm, ci = score(po[r][box], W, gt)
                tbl[f"{r}|{box}|{gt}"] = dict(n=int(m.sum()), metrics=pm, ci=ci)
    res["rungs"] = tbl
    # ---- paired deltas vs previous rung (same objects: those valid for both), AbsRel / RMSE
    deltas = {}
    for box in ("gt", "yolo"):
        for gt in GT_COLS:
            g = pop[gt].to_numpy(float)
            for prev, cur in list(zip(rungs[:-1], rungs[1:])) + [("D2", "D4")]:  # + D4 vs D2: D3 is not kept when it does not help, D4 then builds on D2
                x, y = po[cur][box], po[prev][box]
                m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0) & (g > 0)
                deltas[f"{cur}-{prev}|{box}|{gt}"] = dict(n=int(m.sum()), **B.paired_ci(x[m], y[m], g[m], W["clusters"][m], N_BOOT, SEED, metrics=("abs_rel", "rmse")))
    res["paired_deltas_vs_previous_rung"] = deltas
    # ---- truncation breakdown and horizon fallback rate
    pb = gt_box_rows(pop, hz)
    fl = TR.touch_flags(pb.x1, pb.y1, pb.x2, pb.y2, pb.img_w, pb.img_h, d4["margin_px"])
    touch = fl.any(1)
    res["truncation"] = dict(
        share_boxes_touching=float(touch.mean()),
        share_top_or_bottom=float((fl[:, 2] | fl[:, 3]).mean()),
        abs_rel_z_near_touching={r: abs_rel_pooled(np.where(touch, po[r]["gt"], np.nan), W) for r in rungs},
        abs_rel_z_near_clean={r: abs_rel_pooled(np.where(~touch, po[r]["gt"], np.nan), W) for r in rungs},
    )
    res["horizon"] = dict(
        gate=d3,
        frames_with_valid_vp=float(hz.ok.mean()),
        frame_fallback_rate=float(1 - hz.ok.mean()),
        object_fallback_rate=float(np.mean(~np.isfinite(pb.horizon_row.to_numpy(float)))),
        reasons=hz.reason.value_counts().to_dict(),
        median_vp_minus_cy_px=float(np.nanmedian((hz.y_vp.reindex(W["ft"].index) - W["ft"].cy).to_numpy())),
    )
    # ---- best geometric rung among D2-D4 (base of L2), simplest first
    geo = ["D2", "D3", "D4"]
    sc = [abs_rel_pooled(po[r]["gt"], W) for r in geo]
    res["base_for_L2"] = geo[pick(geo, sc)]
    res["base_selection_abs_rel_z_near"] = dict(zip(geo, sc))
    # ---- final parameters on the full TRAIN set for the selected configs
    Pl, meta = fit_fold(W, hz, -1, d3, d4, d4_hor)
    Pl["base_for_L2"] = res["base_for_L2"]
    res["fit_full_train"] = meta
    dump(run / "ladder_params.json", Pl)
    res["ladder_params_sha256"] = M91.sha256(run / "ladder_params.json")
    res["cv"] = dict(k=CV_K, seed=CV_SEED, fold_info=info, n_boot=N_BOOT, boot_seed=SEED)
    res["wall_s"] = round(time.time() - t0, 1)
    dump(run / "results.json", res)
    print("wrote", run, "wall_s", res["wall_s"])
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["depth"], required=True)
    a = ap.parse_args()
    W = load_world()
    assert (W["df"].split == "train").all()
    stage_depth(W, a)


if __name__ == "__main__":
    main()
