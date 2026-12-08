"""v7 (thesis review): descriptive analyses on Object Val / LODO, never Test D3, no model is re-selected.

  /d/adas_work/.venv/Scripts/python.exe scripts/60_v7_analysis.py

1. Standard per-object metrics (Zhu & Fang ICCV 2019; DistFormer CVIU 2025): AbsRel, SqRel, RMSE, RMSElog, delta<1.25^k,
   for B1, V2 (H_eff), V2-M, FUc, F3c, B2e (DisNet ensemble, near fit), GT and YOLO boxes, by distance bin, class and
   KITTI difficulty; dHash-cluster bootstrap (number of clusters reported).
2. Per-day table (LODO folds) with the same metrics for V2-M and FUc.
3. Mechanism of FUc: per-edge YOLO box error, correlation of the V2-M and GP log errors, synthetic edge jitter on GT
   boxes, additive contact bias of GP, sensitivity to camera height / pitch, convergence of the camera offset, Car-only anchor.
Parameters (H, cue bias/sigma, fm_col, ss_min) are the ones frozen in protocols/protocol_v6.json."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import frame_clusters, load_script, ref_height
from dtt.config import PROJECT_DIR, latest_run, load_config, out_dir, write_json
from dtt.fm_depth import roi_columns
from dtt.fusion import fit_cue, fuse_log
from dtt.metrics import bootstrap_mean_clustered
from dtt.v6 import camera_key, camera_offsets, cues, fit_cues, gp_z, methods, v2m_z

METHODS = ["B1", "V2", "V2-M", "FUc", "F3c", "B2e"]
JITTER_PX = [1, 2, 4]
N_JITTER = 20
OFFSET_N = [10, 25, 50, 100, 200, 500, 1000]
OFFSET_REPEATS = 200


def std_metrics(z, ref, clusters, n_b, seed):
    """Per-object standard metrics with a cluster bootstrap for AbsRel; SqRel, RMSE, RMSElog and delta as point values."""
    z, ref = np.asarray(z, float), np.asarray(ref, float)
    ab = np.abs(z - ref) / ref
    ratio = np.maximum(z / ref, ref / z)
    return dict(
        n=int(len(z)),
        n_clusters=int(len(set(clusters))),
        abs_rel=bootstrap_mean_clustered(ab, clusters, n_b, seed),
        sq_rel=float(np.mean((z - ref) ** 2 / ref)),
        rmse=float(np.sqrt(np.mean((z - ref) ** 2))),
        rmse_log=float(np.sqrt(np.mean((np.log(z) - np.log(ref)) ** 2))),
        **{f"delta_{k}": float(np.mean(ratio < 1.25**k)) for k in (1, 2, 3)},
        bias=float(np.mean((z - ref) / ref)),
    )


def difficulty(o):
    """KITTI levels (cvlibs object benchmark): easy h>=40 px, occluded 0, trunc<=0.15; moderate h>=25, occ<=1, trunc<=0.3."""
    h = (o.y2 - o.y1).to_numpy()
    easy = (h >= 40) & (o.occluded.to_numpy() == 0) & (o.truncated.to_numpy() <= 0.15)
    return np.where(easy, "easy", "moderate")


def predictions(o, b, det, prm, P, asis, b1, disnet, boxes):
    m = methods(cues(b, det, prm, CFG), P)
    h = (b.y2 - b.y1).to_numpy(float)
    out = {
        "V2-M": m["V2-M"],
        "FUc": m["FUc"],
        "F3c": m["F3c"],
        "V2": b.fy.to_numpy(float) * np.array([asis[c] for c in b.cls]) / h,
        "B1": b.fy.to_numpy(float) * np.array([b1[c] for c in b.cls]) / h,
    }
    if disnet is not None:
        d = disnet[(disnet.ref == "near") & (disnet.boxes == boxes)].set_index(
            ["frame", "obj_idx"]
        )
        seeds = [c for c in d.columns if c.startswith("pred_seed")]
        out["B2e"] = d.loc[list(zip(o.frame, o.idx)), seeds].mean(axis=1).to_numpy()
    return out


def mechanism(o, det, prm, P, cfg, n_b, seed, clusters):
    """Why does FUc help with YOLO boxes but not with GT boxes?"""
    res = {}
    # per-edge error of the YOLO box (px, YOLO - GT), and relative height error
    for e in ("y1", "y2"):
        d = o["y" + e] - o[e]
        res[f"yolo_minus_gt_{e}_px"] = dict(
            mean=float(d.mean()),
            median=float(d.median()),
            std=float(d.std()),
            mad_std=float(1.4826 * np.median(np.abs(d - d.median()))),
        )
    hy, hg = o.yy2 - o.yy1, o.y2 - o.y1
    res["height_rel_error"] = dict(
        mean=float(((hy - hg) / hg).mean()), std=float(((hy - hg) / hg).std())
    )
    # correlation of log errors V2-M vs self-calibrated GP, YOLO and GT boxes
    corr = {}
    for boxes in ("yolo", "gt"):
        b = box_table(o, boxes)
        c = cues(b, det, prm, cfg)
        e1, e2 = (
            np.log(c["v2m"] / o.z_near.to_numpy()),
            np.log(c["gpc"] / o.z_near.to_numpy()),
        )
        ok = np.isfinite(e1) & np.isfinite(e2)
        corr[boxes] = dict(
            pearson=float(np.corrcoef(e1[ok], e2[ok])[0, 1]),
            n=int(ok.sum()),
            robust_std_v2m=float(
                1.4826 * np.median(np.abs(e1[ok] - np.median(e1[ok])))
            ),
            robust_std_gpc=float(
                1.4826 * np.median(np.abs(e2[ok] - np.median(e2[ok])))
            ),
        )
    res["log_error_correlation"] = corr
    # synthetic jitter on GT boxes: which edge drives the gain?
    rng = np.random.default_rng(seed)
    base = box_table(o, "gt")
    z = o.z_near.to_numpy()
    jit = {}
    for which in ("top", "bottom", "both"):
        for px in JITTER_PX:
            ar = {k: [] for k in ("V2-M", "GPc", "FUc")}
            for _ in range(N_JITTER):
                b = base.copy()
                if which in ("top", "both"):
                    b["y1"] = b.y1 + rng.normal(0, px, len(b))
                if which in ("bottom", "both"):
                    b["y2"] = b.y2 + rng.normal(0, px, len(b))
                m = methods(cues(b, det, prm, cfg), P)
                for k in ar:
                    ar[k].append(float(np.mean(np.abs(m[k] - z) / z)))
            jit[f"{which}_{px}px"] = {k: float(np.mean(v)) for k, v in ar.items()}
    res["gt_box_jitter"] = jit
    # additive contact bias of GP: regress (Z_GP_selfcal - Z_near) on Z_near, per class
    b = box_table(o, "yolo")
    c = cues(b, det, prm, cfg)
    reg = {}
    for cls in ("Car", "Pedestrian"):
        m = (o.type.to_numpy() == cls) & np.isfinite(c["gpc"])
        if m.sum() > 50:
            slope, icpt = np.polyfit(z[m], c["gpc"][m] - z[m], 1)
            reg[cls] = dict(n=int(m.sum()), intercept_m=float(icpt), slope=float(slope))
    res["gp_additive_bias"] = reg
    # sensitivity: camera height x(0.9, 1.1) and horizon shifts equivalent to pitch +-0.25/0.5 deg
    sens = {}
    for name, ch, dpitch in (
        ("cam_h_x0.9", 0.9, 0),
        ("cam_h_x1.1", 1.1, 0),
        ("pitch_+0.25deg", 1, 0.25),
        ("pitch_-0.25deg", 1, -0.25),
        ("pitch_+0.5deg", 1, 0.5),
        ("pitch_-0.5deg", 1, -0.5),
    ):
        cfg2 = json.loads(json.dumps(cfg))
        cfg2["camera_height_m"] = cfg["camera_height_m"] * ch
        bb = b.copy()
        bb["cy"] = bb.cy + bb.fy * np.tan(
            np.radians(dpitch)
        )  # horizon moves by f*tan(dpitch); applied to objects and detections
        dd = det.copy()
        dd["cy"] = dd.cy + dd.fy * np.tan(np.radians(dpitch))
        m = methods(cues(bb, dd, prm, cfg2), P)
        sens[name] = {
            k: float(np.mean(np.abs(m[k] - z) / z)) for k in ("V2-M", "GPc", "FUc")
        }
    m = methods(c, P)
    sens["nominal"] = {
        k: float(np.mean(np.abs(m[k] - z) / z)) for k in ("V2-M", "GPc", "FUc")
    }
    res["sensitivity_yolo"] = sens
    return res


def offset_convergence(det, prm, cfg, seed):
    """Camera offset estimated from N random detections vs from all detections of that camera (Val days)."""
    rng = np.random.default_rng(seed)
    out = {}
    key = camera_key(det.fy, det.cy)
    full = camera_offsets(det, prm["H"], prm["fm_col"], cfg)
    for k in np.unique(key):
        d = det[key == k]
        if len(d) < max(OFFSET_N):
            continue
        ref = full[str(k)]["gp"]["offset"]
        row = {}
        for n in OFFSET_N:
            err = [
                camera_offsets(
                    d.iloc[rng.choice(len(d), n, replace=False)],
                    prm["H"],
                    prm["fm_col"],
                    cfg,
                )[str(k)]["gp"]["offset"]
                - ref
                for _ in range(OFFSET_REPEATS)
            ]
            row[str(n)] = dict(
                p95_abs_log_error=float(np.nanpercentile(np.abs(err), 95)),
                std=float(np.nanstd(err)),
            )
        out[str(k)] = dict(n_detections=int(len(d)), full_offset=ref, by_n=row)
    return out


def car_only_offsets(det, prm, cfg):
    d = det[det.cls == "Car"]
    return {
        k: v["gp"]["offset"]
        for k, v in camera_offsets(d, prm["H"], prm["fm_col"], cfg).items()
    }


CFG = None
box_table = None


def main():
    global CFG, box_table
    cfg = CFG = load_config()
    sel = load_script("52_select_v6.py")
    proto = json.loads((PROJECT_DIR / cfg["v6"]["protocol_path"]).read_text())
    prm_all = proto["params"]
    prm = dict(H=prm_all["H"], fm_col=prm_all["fm_col"], ss_min=prm_all["ss_min"])
    P = prm_all["cue_params"]
    objs, det, gt_fm, det_fm, info, fm_run, _ = sel.load_tables(cfg)
    assert fm_run == proto["fm_cache_run"]
    cols = roi_columns(cfg["v6"]["fm_rois"], cfg["v6"]["fm_percentiles"])
    box_table = lambda o, boxes: sel.rows(o, boxes, det_fm, gt_fm, cols)[1]  # noqa: E731
    asis = json.loads(
        (latest_run(cfg, "distance_val_yolo") / "priors_eff.json").read_text()
    )["priors"]
    b1 = cfg["prior_fixed_h"]
    disnet = pd.read_csv(
        latest_run(cfg, "disnet_reference") / "disnet_val_predictions.csv",
        dtype={"frame": str},
    )
    n_b, seed = cfg["v6"]["decision"]["bootstrap_n"], cfg["seed"]
    edges = [0, 10, 20, 40, 60, 1e9]
    res = dict(test_drop=info, protocol=cfg["v6"]["protocol_path"], fm_cache_run=fm_run)

    val = objs[(objs.split == "val") & objs.matched].reset_index(drop=True)
    clusters = val.frame.map(frame_clusters(cfg, sorted(val.frame.unique()))).to_numpy()
    z = val.z_near.to_numpy()
    res["val"] = {}
    for boxes in ("yolo", "gt"):
        pr = predictions(
            val, box_table(val, boxes), det, prm, P, asis, b1, disnet, boxes
        )
        bins = np.digitize(z, edges[1:-1])
        diff = difficulty(val)
        cls = (val.ycls if boxes == "yolo" else val.type).to_numpy()
        res["val"][boxes] = {
            k: dict(
                all=std_metrics(p, z, clusters, n_b, seed),
                by_bin={
                    f"{edges[i]}-{edges[i + 1]:g}": std_metrics(
                        p[bins == i], z[bins == i], clusters[bins == i], 2000, seed
                    )
                    for i in range(len(edges) - 1)
                    if (bins == i).sum() >= 20
                },
                by_class={
                    c: std_metrics(
                        p[cls == c], z[cls == c], clusters[cls == c], 2000, seed
                    )
                    for c in sorted(set(cls))
                    if (cls == c).sum() >= 20
                },
                by_difficulty={
                    d: std_metrics(
                        p[diff == d], z[diff == d], clusters[diff == d], 2000, seed
                    )
                    for d in ("easy", "moderate")
                },
            )
            for k, p in pr.items()
        }
        print(
            boxes,
            {
                k: round(v["all"]["abs_rel"]["est"], 4)
                for k, v in res["val"][boxes].items()
            },
            flush=True,
        )

    # per-day (LODO): refit H and cue parameters on the other days, as 53_lodo_v6.py
    res["per_day"] = {}
    for day in sorted(objs.day.unique()):
        fit, ev = objs[objs.day != day], objs[objs.day == day]
        H = ref_height(fit, "near", cfg["filter"]["classes"])
        fo, fb = sel.rows(fit, "yolo", det_fm, gt_fm, cols)
        Q = dict(prm, H=H)
        Pd = fit_cues(cues(fb, det, Q, cfg), fo.z_near.to_numpy(), cfg)
        eo, eb = sel.rows(ev, "yolo", det_fm, gt_fm, cols)
        m = methods(cues(eb, det, Q, cfg), Pd)
        cl = eo.frame.map(frame_clusters(cfg, sorted(eo.frame.unique()))).to_numpy()
        res["per_day"][day] = {
            k: std_metrics(m[k], eo.z_near.to_numpy(), cl, 2000, seed)
            for k in ("V2-M", "FUc", "F3c")
        }
        print(
            day,
            {k: round(v["abs_rel"]["est"], 4) for k, v in res["per_day"][day].items()},
            flush=True,
        )

    res["mechanism_val"] = mechanism(val, det, prm, P, cfg, n_b, seed, clusters)
    vdet = det[det.frame.isin(set(objs[objs.split == "val"].frame))]
    res["offset_convergence_val"] = offset_convergence(vdet, prm, cfg, seed)
    res["car_only_offsets"] = car_only_offsets(det, prm, cfg)
    res["all_class_offsets"] = {
        k: v["gp"]["offset"]
        for k, v in camera_offsets(det, prm["H"], prm["fm_col"], cfg).items()
    }
    run = out_dir(cfg, "v7_analysis")
    write_json(run / "v7_analysis.json", res, cfg, n_samples=len(val), seed=seed)
    print(
        json.dumps(
            {k: res[k] for k in ("car_only_offsets", "all_class_offsets")}, indent=1
        )
    )
    print(json.dumps(res["mechanism_val"], indent=1)[:4000])
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
