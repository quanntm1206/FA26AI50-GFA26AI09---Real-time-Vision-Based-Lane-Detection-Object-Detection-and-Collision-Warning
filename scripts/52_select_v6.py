"""v6 steps 4-5: oracle go/no-go on the HOLDOUT, then all candidates on Object Val; pick CAND and write the protocol.

  /d/adas_work/.venv_paper/Scripts/python.exe scripts/52_select_v6.py [--lock-protocol]

Reference = nearest face. Every fitted number comes from train-D1 minus holdout, YOLO-matched objects:
  H[class] (V2-M, GT boxes, = protocols/priors_near_v2m.json), bias + sigma(Z) of each cue (fusion.fit_cue).
Hyper-parameters (depth ROI/percentile, minimum other detections of the frame scale) are chosen on holdout AbsRel.
CAND = lowest Val AbsRel (near, YOLO boxes) among the allowed candidates; within v6.tie_margin the simpler one wins
(v6.complexity_order). The Test day is dropped right after loading and never used."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import (
    add_cx,
    assert_no_test_day,
    fit_set,
    load_audit_objects,
    ref_height,
)
from dtt.config import (
    PROJECT_DIR,
    latest_run,
    load_config,
    out_dir,
    path_of,
    write_json,
)
from dtt.fm_depth import roi_columns
from dtt.metrics import (
    bin_labels,
    bin_names,
    bootstrap_diff,
    bootstrap_mean,
    per_object_value,
)
from dtt.v6 import CANDIDATES, box_rows, camera_key, camera_offsets, cues, detections, fit_cues, match_dets, methods

FM_FAMILY = ["FM", "FMc", "SS", "FF", "FFc", "F3", "F3c", "GS"]


def load_tables(cfg):
    """Non-test objects matched to detections + detection rows with depth statistics."""
    kept, frames, info = load_audit_objects(cfg)
    add_cx(kept, cfg)
    assert_no_test_day(kept, cfg)
    run = latest_run(cfg, "fm_cache")
    meta = json.loads((run / "fm_cache.json").read_text())
    assert not meta["smoke"], f"{run} is a smoke run"
    det_fm = pd.read_csv(run / "det_fm.csv", dtype={"frame": str})
    gt_fm = pd.read_csv(run / "gt_fm.csv", dtype={"frame": str})
    det = detections(cfg, frames).merge(det_fm, on=["frame", "det_idx"], how="left")
    objs = match_dets(kept, det, cfg["yolo"]["match_iou"])
    objs = objs[objs.near_ok].reset_index(drop=True)
    return objs, det, gt_fm, det_fm, info, run.name, meta


def rows(objs, boxes, det_fm, gt_fm, cols):
    o = objs[objs.matched]  # YOLO-matched objects: the same set for both box types
    return o.reset_index(drop=True), box_rows(o, boxes, gt_fm, det_fm, cols)


def absrel(z, ref):
    return float(np.mean(np.abs(z - ref) / ref))


def fit_all(fit_o, fit_b, det, H, fm_col, ss_min, cfg):
    Q = dict(H=H, fm_col=fm_col, ss_min=int(ss_min))
    return Q, fit_cues(cues(fit_b, det, Q, cfg), fit_o.z_near.to_numpy(), cfg)


def pick(ar: dict, allowed, order, margin):
    best = min(ar[k] for k in allowed)
    return next(k for k in order if k in allowed and ar[k] <= best + margin)


def fuc_one(fy, cy, y2, box_h, H, gp_offset, cam_h, horizon, gp_min, P):
    """FUc for ONE object with plain floats (what an app runs per object; the camera GP offset is a running value)."""
    z_v = fy * H / box_h
    dy = y2 - (cy + horizon)
    num, den = 0.0, 0.0
    for z, p in ((z_v, P["v2m"]), ((fy * cam_h / dy) * np.exp(-gp_offset) if dy > gp_min else None, P["gpc"])):
        if z is None:
            continue
        zc = z * np.exp(-p["bias"])
        w = 1.0 / max(p["a"] + p["b"] * zc, p["sigma_min"]) ** 2
        num += w * np.log(zc)
        den += w
    return float(np.exp(num / den))


def latency_ms(b, det, Q, P, cfg, n=500):
    """p50 / p95 of the per-object FUc computation (fuc_one, CPU). Checked equal to v6.methods on the same objects first."""
    off = camera_offsets(det, Q["H"], Q["fm_col"], cfg)
    keys = camera_key(b.fy, b.cy)
    ref = methods(cues(b, det, Q, cfg), P)["FUc"]
    edge_ok = (b.y2 < b.img_h - cfg["v6"]["gp_bottom_edge_px"]).to_numpy()
    args = [(r.fy, r.cy, r.y2, r.y2 - r.y1, Q["H"][r.cls], off[str(k)]["gp"]["offset"] if e else 0.0)
            for r, k, e in zip(b.itertuples(), keys, edge_ok)]
    const = (cfg["camera_height_m"], cfg["horizon_offset_px"], cfg["gp_min_px"], P)
    one = np.array([fuc_one(*a, *const) if e else ref[i] for i, (a, e) in enumerate(zip(args, edge_ok))])
    max_rel = float(np.max(np.abs(one - ref) / ref))
    assert max_rel < 1e-9, f"fuc_one differs from v6.methods FUc ({max_rel})"
    t = []
    for i in range(n):
        a = args[i % len(args)]
        s = time.perf_counter()
        fuc_one(*a, *const)
        t.append((time.perf_counter() - s) * 1000)
    return dict(p50=float(np.percentile(t, 50)), p95=float(np.percentile(t, 95)), n=n, max_rel_diff_vs_methods=max_rel,
                note="FUc per object in plain Python/numpy floats; the camera offset is computed once per camera, not per object")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock-protocol", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    v6, classes = cfg["v6"], cfg["filter"]["classes"]
    objs, det, gt_fm, det_fm, info, fm_run, fm_meta = load_tables(cfg)
    cols = roi_columns(v6["fm_rois"], v6["fm_percentiles"])
    fit = fit_set(objs)
    H = ref_height(fit, "near", classes)
    pri = json.loads((PROJECT_DIR / "protocols" / "priors_near_v2m.json").read_text())[
        "priors"
    ]
    assert all(abs(H[c] - pri[c]) < 1e-9 for c in classes), (
        "V2-M priors differ from protocols/priors_near_v2m.json"
    )
    hold = objs[(objs.split == "train") & objs.holdout]
    val = objs[objs.split == "val"]
    fit_o, fit_b = rows(fit, "yolo", det_fm, gt_fm, cols)
    hold_o, hold_b = rows(hold, "yolo", det_fm, gt_fm, cols)
    zh = hold_o.z_near.to_numpy()

    # ---- hyper-parameters on the holdout
    hp = {"fm_col": {}, "ss_min": {}}
    for col in cols:
        Q, P = fit_all(fit_o, fit_b, det, H, col, 1, cfg)
        hp["fm_col"][col] = absrel(methods(cues(hold_b, det, Q, cfg), P)["FM"], zh)
    fm_col = min(cols, key=lambda c: (hp["fm_col"][c], cols.index(c)))
    for k in v6["ss_min_objects"]:
        Q, P = fit_all(fit_o, fit_b, det, H, fm_col, k, cfg)
        hp["ss_min"][str(k)] = absrel(methods(cues(hold_b, det, Q, cfg), P)["SS"], zh)
    ss_min = min(v6["ss_min_objects"], key=lambda k: (hp["ss_min"][str(k)], k))
    Q, P = fit_all(fit_o, fit_b, det, H, fm_col, ss_min, cfg)
    print(f"holdout: fm_col={fm_col} ss_min={ss_min}", flush=True)

    # ---- oracle / go-no-go on the holdout
    ch = cues(hold_b, det, Q, cfg)
    mh = methods(ch, P)
    oracle = {k: absrel(mh[k], zh) for k in ["V2-M"] + CANDIDATES}
    oracle["raw_cue_log_error"] = {
        k: dict(
            n=int(np.isfinite(ch[k]).sum()),
            coverage=float(np.isfinite(ch[k]).mean()),
            median=float(np.nanmedian(np.log(ch[k] / zh))),
            robust_std=float(
                1.4826
                * np.nanmedian(
                    np.abs(np.log(ch[k] / zh) - np.nanmedian(np.log(ch[k] / zh)))
                )
            ),
        )
        for k in ("v2m", "gp", "fm", "ss")
    }
    fm_raw = float(np.nanmean(np.abs(ch["fm"] - zh) / zh))
    nogo = fm_raw > v6["fm_nogo_absrel"] and oracle["SS"] >= oracle["V2-M"]
    allowed = [k for k in CANDIDATES if not (nogo and k in FM_FAMILY)]
    print(
        f"oracle holdout AbsRel: {json.dumps({k: round(v, 4) for k, v in oracle.items() if not isinstance(v, dict)})}; "
        f"FM raw {fm_raw:.4f} -> {'NO-GO' if nogo else 'GO'}",
        flush=True,
    )

    # ---- Val
    res_val = {}
    val_o, _ = rows(val, "yolo", det_fm, gt_fm, cols)
    z, fr = val_o.z_near.to_numpy(), val_o.frame.to_numpy()
    n_b, seed = cfg["bootstrap"]["n"], cfg["seed"]
    edges = cfg["distance_bins_m"]
    for boxes in ("yolo", "gt"):
        _, vb = rows(val, boxes, det_fm, gt_fm, cols)
        m = methods(cues(vb, det, Q, cfg), P)
        ab = {k: per_object_value(p, z, "abs_rel") for k, p in m.items()}
        bins = bin_labels(z, edges)
        cls = vb.cls.to_numpy()
        res_val[boxes] = {
            k: dict(
                abs_rel=bootstrap_mean(ab[k], fr, n_b, seed),
                bias=bootstrap_mean(
                    per_object_value(m[k], z, "bias"), fr, n_b, seed, "bias"
                ),
                paired_vs_V2M=bootstrap_diff(ab[k], ab["V2-M"], fr, n_b, seed)
                if k != "V2-M"
                else None,
                by_bin={
                    bn: float(ab[k][bins == bn].mean())
                    for bn in bin_names(edges)
                    if (bins == bn).any()
                },
                by_class={
                    c: dict(
                        n=int((cls == c).sum()), abs_rel=float(ab[k][cls == c].mean())
                    )
                    for c in sorted(set(cls))
                },
            )
            for k in m
        }
        if boxes == "yolo":
            gp_cov = float(np.isfinite(gp := cues(vb, det, Q, cfg)["gp"]).mean())
    ar_val = {k: res_val["yolo"][k]["abs_rel"]["est"] for k in allowed}
    cand = pick(ar_val, allowed, v6["complexity_order"], v6["tie_margin"])
    print(
        "Val near YOLO AbsRel:",
        {k: round(v["abs_rel"]["est"], 4) for k, v in res_val["yolo"].items()},
        "-> CAND",
        cand,
        flush=True,
    )
    lat = latency_ms(
        val_o.pipe(lambda o: box_rows(o, "yolo", gt_fm, det_fm, cols)), det, Q, P, cfg
    )

    run = out_dir(cfg, "select_v6")
    params = dict(H=H, fm_col=fm_col, ss_min=int(ss_min), cue_params=P)
    out = dict(
        test_drop=info,
        fm_cache_run=fm_run,
        fm_model=fm_meta["model"],
        fm_weights_sha256=fm_meta["weights_sha256"],
        fm_n_params=fm_meta["n_params"],
        fm_ms_per_image=fm_meta["ms_per_image"],
        n_fit=len(fit_o),
        n_holdout=len(hold_o),
        n_val=len(val_o),
        hyper_holdout=hp,
        params=params,
        oracle_holdout=oracle,
        fm_raw_holdout_absrel=fm_raw,
        fm_family_nogo=nogo,
        allowed=allowed,
        val=res_val,
        val_gp_coverage=gp_cov,
        cand=cand,
        latency_geometry_ms=lat,
    )
    write_json(run / "select_v6.json", out, cfg, n_samples=len(val_o))
    proto = dict(
        version="v6",
        written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        select_run=run.name,
        fm_cache_run=fm_run,
        question="Does a ground-plane / depth-model cue reduce the nearest-face distance error of V2-M?",
        test="KITTI Object Test day D3, THIRD opening (opened 2026-10-28 twice before; V2-M and the v6 cues never scored on it)",
        primary=dict(
            endpoint="AbsRel(CAND) - AbsRel(V2-M), near reference, YOLOv10s boxes (same detection cache as Test #2), IoU >= 0.5",
            bootstrap=f"paired, dHash clusters of the Test frames, {v6['decision']['bootstrap_n']} resamples, seed {cfg['seed']}",
        ),
        frozen_methods=dict(
            cand=cand,
            baseline="V2-M",
            secondary=[k for k in CANDIDATES if k != cand] + ["V2-asis", "B1"],
            not_scored="B2e (DisNet): models were not saved; its centre-reference Test #2 number 0.0737 is quoted only",
        ),
        params=params,
        gates=v6["decision"],
        config_v6={k: v for k, v in v6.items() if k != "decision"},  # every v6 setting, frozen with the protocol
        config_ground=dict(camera_height_m=cfg["camera_height_m"], horizon_offset_px=cfg["horizon_offset_px"], gp_min_px=cfg["gp_min_px"]),
        reproduction_check="V2-asis, centre reference, YOLO boxes must give 0.0781 on n = 1247 (Test #2)",
        rules="No method, parameter or gate changes after the Test run. A code bug found afterwards is fixed, re-run and reported.",
    )
    (run / "protocol_v6_draft.json").write_text(
        json.dumps(proto, indent=2), encoding="utf-8"
    )
    if args.lock_protocol:
        (PROJECT_DIR / v6["protocol_path"]).write_text(
            json.dumps(proto, indent=2), encoding="utf-8"
        )
        print("protocol written:", v6["protocol_path"])
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
