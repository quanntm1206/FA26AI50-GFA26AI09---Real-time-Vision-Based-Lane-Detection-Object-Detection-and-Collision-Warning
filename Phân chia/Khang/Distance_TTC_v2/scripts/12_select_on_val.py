"""v4 step 5-6: fit the candidate distance models, choose hyper-parameters on the HOLDOUT, compare everything on Object Val,
pick CAND and write the protocol that locks the confirmation test.

  /d/adas_work/.venv_paper/Scripts/python.exe scripts/12_select_on_val.py
  (run scripts/12b_disnet_reference.py first, with the other venv: it makes the DisNet predictions merged here)

Methods: V2-asis, V2-M, G (class height + offset), P0/P1 (paper SVR), S1/S2/S3 (residual SVR on G), the best SVR refitted on
YOLO boxes, C (contour-tightened box + best geometry), B2/B2e (DisNet). Every learned method is fitted on the reference it is
scored against (near = primary, center = secondary); V2-asis is the old centre-fitted H_eff.
Hyper-parameters are chosen on holdout AbsRel only. KITTI Tracking is NOT touched here (locked confirmation set).
The Test day is dropped right after loading and never used."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import (
    REF_COL,
    REFS,
    add_cx,
    assert_no_dup_leak,
    assert_no_test_day,
    fit_set,
    for_ref,
    frame_clusters,
    jitter_sensitivity,
    load_audit_objects,
    load_script,
    match_yolo,
    ref_height,
    subgroups,
    val_with_yolo,
)
from dtt.config import (
    PROJECT_DIR,
    latest_run,
    load_config,
    out_dir,
    path_of,
    write_json,
)
from dtt.contour import tighten_box
from dtt.geometry import apply_height_offset, fit_height_offset
from dtt.metrics import bin_labels, bootstrap_diff, bootstrap_mean, per_object_value
from dtt.residual_svr import (
    FEATURE_NAMES,
    FEATURES,
    ResidualSVR,
    box_table,
    export_numpy,
    n_features,
    select_candidate,
    timing_ms,
)

plt.rcParams.update(
    {"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 12}
)
CHAIN_PREV = {
    "G": "V2-M",
    "S1": "G",
    "S2": "S1",
    "S3": "S2",
    "P1": "P0",
}  # paired delta vs the previous row
ROW_ORDER = [
    "V2-asis",
    "V2-M",
    "G",
    "S1",
    "S2",
    "S3",
    "P0",
    "P1",
    "YOLOFIT",
    "C",
    "B2",
    "B2e",
]


# ------------------------------------------------------------------ geometry methods on a box table
def geometry_params(fit, ref, classes):
    f = for_ref(fit, ref)
    return dict(
        H=ref_height(f, ref, classes), G=fit_height_offset(f, REF_COL[ref], classes)
    )


def v2m(b, P):
    return (
        b.fy.to_numpy(float)
        * np.array([P["H"][c] for c in b.cls])
        / (b.y2 - b.y1).to_numpy(float)
    )


def gmethod(b, P):
    return apply_height_offset(
        b.fy.to_numpy(float), P["G"], b.cls, (b.y2 - b.y1).to_numpy(float)
    )


# ------------------------------------------------------------------ grid search on the holdout
def one_fit(name, G, classes, C, eps, gamma, floor, fb, fz, hb, hz):
    m = ResidualSVR(name, G, classes, C, eps, gamma, floor).fit(fb, fz)
    ar = float(np.mean(np.abs(m.predict(hb) - hz) / hz))
    return m, dict(
        C=C,
        epsilon=eps,
        holdout_abs_rel=ar,
        n_support_vectors=int(len(m.svr.support_vectors_)),
    )


def grid_search(name, G, classes, cfg, fb, fz, hb, hz):
    """Fit every (C, epsilon) of the config grid on the fit set; keep the one with the lowest holdout AbsRel (first wins ties)."""
    s = cfg["v4"]["svr"]
    eps = s["epsilon_z"] if FEATURES[name][0] == "abs" else s["epsilon_log"]
    out = Parallel(n_jobs=s["n_jobs"])(
        delayed(one_fit)(
            name, G, classes, C, e, s["gamma"], cfg["filter"]["min_z_m"], fb, fz, hb, hz
        )
        for C in s["C"]
        for e in eps
    )
    best = min(range(len(out)), key=lambda i: (out[i][1]["holdout_abs_rel"], i))
    log = [dict(o[1], chosen=(i == best)) for i, o in enumerate(out)]
    print(
        f"  {name}: best C={out[best][1]['C']} eps={out[best][1]['epsilon']} holdout AbsRel {out[best][1]['holdout_abs_rel']:.4f}",
        flush=True,
    )
    return out[best][0], log


# ------------------------------------------------------------------ metrics rows
def obj_values(preds, z):
    """Per-object metric values; `preds` = list of predictions (DisNet seeds) -> values averaged over the list."""
    v = {
        m: np.mean([per_object_value(p, z, m) for p in preds], axis=0)
        for m in ["abs_rel", "mae", "bias", "delta10"]
    }
    v["acc_sym"] = np.mean([np.minimum(p / z, z / p) * 100 for p in preds], axis=0)
    return v


def metric_row(vals, fr, cfg):
    n_b, seed = cfg["bootstrap"]["n"], cfg["seed"]
    r = {
        m: bootstrap_mean(vals[m], fr, n_b, seed, m)
        for m in ["abs_rel", "mae", "bias", "delta10"]
    }
    r["acc_sym_pct"] = float(vals["acc_sym"].mean())
    r["n"] = int(len(fr))
    return r


def ablation(allvals, fr, cfg):
    """{method: row} with paired AbsRel difference vs the previous row of the chain and vs V2-M (frame bootstrap)."""
    n_b, seed = cfg["bootstrap"]["n"], cfg["seed"]
    out = {}
    for name, vals in allvals.items():
        r = metric_row(vals, fr, cfg)
        if name in CHAIN_PREV and CHAIN_PREV[name] in allvals:
            r["paired_vs_previous"] = dict(
                previous=CHAIN_PREV[name],
                **bootstrap_diff(
                    vals["abs_rel"], allvals[CHAIN_PREV[name]]["abs_rel"], fr, n_b, seed
                ),
            )
        if name != "V2-M":
            r["paired_vs_V2-M"] = bootstrap_diff(
                vals["abs_rel"], allvals["V2-M"]["abs_rel"], fr, n_b, seed
            )
        out[name] = r
    return out


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tightened_table(cfg, vm, by):
    """YOLO boxes of the Val objects shrunk to the object contour (images of Val frames only)."""
    root, p = path_of(cfg, "kitti_object") / "image_2", cfg["v4"]["contour"]
    boxes, imgs = [], {}
    for fr, row in zip(vm.frame, by.itertuples()):
        if fr not in imgs:
            imgs[fr] = cv2.imread(str(root / f"{fr}.png"))
        boxes.append(tighten_box(imgs[fr], [row.x1, row.y1, row.x2, row.y2], p))
    b = by.copy()
    b[["x1", "y1", "x2", "y2"]] = np.array(boxes)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock-protocol", action="store_true", help="write protocols/protocol_v4.json (otherwise only a draft inside the run folder)")
    args = ap.parse_args()
    cfg = load_config()
    s_cfg, classes, edges = (
        cfg["v4"]["svr"],
        cfg["filter"]["classes"],
        cfg["distance_bins_m"],
    )
    kept, frames, info = load_audit_objects(cfg)
    add_cx(kept, cfg)
    assert_no_test_day(kept, cfg)
    print("Test rows dropped:", info, flush=True)
    run = out_dir(cfg, "select_on_val")
    fit = fit_set(kept)
    hold = kept[(kept.split == "train") & kept.holdout]
    dup_pairs = assert_no_dup_leak(cfg, kept)
    mod03 = load_script("03_run_distance.py")
    vm_all = val_with_yolo(cfg, mod03, kept, frames)
    assert_no_test_day(vm_all, cfg)
    vm = vm_all[vm_all.matched].reset_index(
        drop=True
    )  # SAME objects for every row (needs a YOLO box)
    fr = vm.frame.to_numpy()
    res = dict(
        test_drop=info,
        near_duplicate_pairs_fit_vs_holdout=dup_pairs,
        n_fit=len(fit),
        n_holdout=len(hold),
        n_val_filtered=len(vm_all),
        n_val_matched_used_for_all_rows=len(vm),
        note="All Val rows use the YOLO-matched objects (n_val_matched_used_for_all_rows). GT-box rows use the GT box and GT class; "
        "YOLO-box rows use the YOLO box and detector class. Hyper-parameters chosen on holdout AbsRel with GT boxes "
        "(YOLO-fit variant: holdout YOLO boxes).",
    )
    asis = json.loads(
        (
            path_of(cfg, "outputs")
            / f"{cfg['v4']['audit']['baseline_stamp']}_distance_val_yolo"
            / "priors_eff.json"
        ).read_text()
    )["priors"]
    dn = pd.read_csv(
        latest_run(cfg, "disnet_reference") / "disnet_val_predictions.csv",
        dtype={"frame": str},
    )
    seeds = [f"pred_seed{s}" for s in cfg["seeds_disnet"]]

    # YOLO-matched fit/holdout sets (only the YOLO-fit variant needs them)
    fit_frames, hold_frames = sorted(fit.frame.unique()), sorted(hold.frame.unique())
    fit_y = match_yolo(cfg, mod03, fit, fit_frames)
    hold_y = match_yolo(cfg, mod03, hold, hold_frames)
    fit_y, hold_y = fit_y[fit_y.matched], hold_y[hold_y.matched]

    models, grids, params, preds, zs, tables = {}, {}, {}, {}, {}, {}
    for ref in REFS:
        col = REF_COL[ref]
        print(f"== reference {ref}: fitting", flush=True)
        P = params[ref] = geometry_params(fit, ref, classes)
        f, h = for_ref(fit, ref), for_ref(hold, ref)
        fb, fz, hb, hz = (
            box_table(f, "gt"),
            f[col].to_numpy(),
            box_table(h, "gt"),
            h[col].to_numpy(),
        )
        models[ref], grids[ref] = {}, {}
        for name in FEATURES:
            models[ref][name], grids[ref][name] = grid_search(
                name, P["G"], classes, cfg, fb, fz, hb, hz
            )
        v = for_ref(vm, ref)
        assert len(v) == len(vm), "near filter changed the Val set"
        z = zs[ref] = v[col].to_numpy()
        tables[ref] = dict(gt=box_table(v, "gt"), yolo=box_table(v, "yolo"))
        preds[ref] = {}
        for boxes, b in tables[ref].items():
            p = preds[ref][boxes] = {
                "V2-asis": [v2m(b, dict(H=asis))],
                "V2-M": [v2m(b, P)],
                "G": [gmethod(b, P)],
            }
            for name, m in models[ref].items():
                p[name] = [m.predict(b)]
            d = dn[(dn.ref == ref) & (dn.boxes == boxes)].set_index(
                ["frame", "obj_idx"]
            )
            d = d.loc[list(zip(vm.frame, vm.idx))]
            p["B2"] = [d[c].to_numpy() for c in seeds]
            p["B2e"] = [d[seeds].mean(axis=1).to_numpy()]

    # ---- near, YOLO boxes: CAND selection, YOLO-fit variant, contour method C
    near_y = {k: v for k, v in preds["near"]["yolo"].items()}
    ar_near = {
        k: float(np.mean(np.abs(near_y[k][0] - zs["near"]) / zs["near"]))
        for k in s_cfg["candidates"]
    }
    nfeat = {k: n_features(k, len(classes)) for k in s_cfg["candidates"]}
    base = select_candidate(ar_near, nfeat, s_cfg["tie_margin"])
    print(
        f"best SVR on Val (near, YOLO): {base}; refitting it on YOLO-matched fit boxes",
        flush=True,
    )
    P = params["near"]
    fy_b, hy_b = for_ref(fit_y, "near"), for_ref(hold_y, "near")
    yolo_model, grids["near"]["YOLOFIT"] = grid_search(
        base,
        P["G"],
        classes,
        cfg,
        box_table(fy_b, "yolo"),
        fy_b.z_near.to_numpy(),
        box_table(hy_b, "yolo"),
        hy_b.z_near.to_numpy(),
    )
    preds["near"]["yolo"]["YOLOFIT"] = [yolo_model.predict(tables["near"]["yolo"])]
    ar_near["YOLOFIT"], nfeat["YOLOFIT"] = (
        float(
            np.mean(
                np.abs(preds["near"]["yolo"]["YOLOFIT"][0] - zs["near"]) / zs["near"]
            )
        ),
        nfeat[base],
    )
    cand_name = select_candidate(ar_near, nfeat, s_cfg["tie_margin"])
    print("CAND =", cand_name, ar_near, flush=True)

    tight = tightened_table(cfg, vm, tables["near"]["yolo"])
    geo_ar = {
        g: float(
            np.mean(
                np.abs(fn(tables["near"]["yolo"], params["near"]) - zs["near"])
                / zs["near"]
            )
        )
        for g, fn in [("V2-M", v2m), ("G", gmethod)]
    }
    geo = min(geo_ar, key=geo_ar.get)
    for ref in REFS:
        tt = tight.copy()
        preds[ref]["yolo"]["C"] = [(v2m if geo == "V2-M" else gmethod)(tt, params[ref])]
    res["C"] = dict(
        geometry=geo,
        geometry_val_abs_rel_near=geo_ar,
        boxes_changed_pct=float(
            (
                tight[["x1", "y1", "x2", "y2"]].to_numpy()
                != tables["near"]["yolo"][["x1", "y1", "x2", "y2"]].to_numpy()
            )
            .any(1)
            .mean()
            * 100
        ),
        mean_height_shrink_pct=float(
            (
                1
                - (tight.y2 - tight.y1)
                / (tables["near"]["yolo"].y2 - tables["near"]["yolo"].y1)
            ).mean()
            * 100
        ),
    )

    # ---- tables
    res["hyperparameters_chosen"] = {
        ref: {
            n: {
                k: g[k]
                for k in ("C", "epsilon", "holdout_abs_rel", "n_support_vectors")
            }
            for n, gl in grids[ref].items()
            for g in gl
            if g["chosen"]
        }
        for ref in REFS
    }
    res["grid"] = grids
    res["geometry_params"] = {
        ref: {
            "H": params[ref]["H"],
            "G": {c: list(v) for c, v in params[ref]["G"].items()},
        }
        for ref in REFS
    }
    res["ablation"] = {}
    for ref in REFS:
        res["ablation"][ref] = {}
        for boxes in ["yolo", "gt"]:
            allvals = {k: obj_values(v, zs[ref]) for k, v in preds[ref][boxes].items()}
            allvals = {k: allvals[k] for k in ROW_ORDER if k in allvals}
            res["ablation"][ref][boxes] = ablation(allvals, fr, cfg)
            if boxes == "yolo" and ref == "near":
                near_vals = allvals
    res["sanity_P0_yolo_near_abs_rel"] = ar_near["P0"]
    res["sanity_P0_in_0.07_0.10"] = bool(0.07 <= ar_near["P0"] <= 0.10)

    # ---- mechanism check (near, YOLO)
    z = zs["near"]
    groups = {
        "class": vm.type.to_numpy(),
        "distance_bin_m": bin_labels(z, edges),
        "occluded": vm.occluded.to_numpy().astype(str),
        "class_mismatch": (vm.ycls != vm.type).to_numpy().astype(str),
    }
    res["mechanism_near_yolo"] = {
        m: {
            k: subgroups(
                preds["near"]["yolo"][m][0], z, g
            )
            for k, g in groups.items()
        }
        for m in ["V2-M", "G", "S1", "S2", "S3", "P0", "P1", "YOLOFIT"]
    }

    # ---- CAND: save, R5, R6, latency
    cand_ref = "near"
    cand = yolo_model if cand_name == "YOLOFIT" else models["near"][cand_name]
    cand_boxes = "yolo"
    cand_params = export_numpy(cand)
    npz = run / "cand_near.npz"
    np.savez(npz, **cand_params)
    geo_json = run / "cand_geometry.json"
    hyper = dict(
        C=cand.C, epsilon=cand.epsilon, gamma="scale", gamma_value=float(cand.gamma_)
    )
    base_name = base if cand_name == "YOLOFIT" else cand_name
    write_json(
        geo_json,
        dict(
            method=cand_name,
            base_features=base_name,
            kind=cand.kind,
            classes=classes,
            G={c: list(v) for c, v in params["near"]["G"].items()},
            hyper=hyper,
            z_floor=cfg["filter"]["min_z_m"],
            reference="near",
        ),
        cfg,
    )
    b_y = tables["near"]["yolo"]
    assert (
        np.max(np.abs(cand.predict(b_y) - cand.predict_numpy(b_y, cand_params))) < 1e-6
    )
    res["cand"] = dict(
        name=cand_name,
        base_features=base_name,
        hyper=hyper,
        n_support_vectors=int(len(cand.svr.support_vectors_)),
        npz_bytes=npz.stat().st_size,
        val_abs_rel_near_yolo=ar_near[cand_name],
        numpy_sklearn_max_diff=float(
            np.max(np.abs(cand.predict(b_y) - cand.predict_numpy(b_y, cand_params)))
        ),
    )

    def jit(model):
        def predict(h, w):
            b2 = b_y.copy()
            b2["y2"] = b2.y1 + h
            b2["x2"] = b2.x1 + w
            return model(b2)

        return predict

    res["r5"] = {
        "CAND": jitter_sensitivity(
            jit(lambda b: cand.predict_numpy(b, cand_params)),
            (b_y.y2 - b_y.y1),
            (b_y.x2 - b_y.x1),
            z,
            edges,
            cfg["v4"]["repeatability"]["jitter_px"],
        ),
        "V2-M": jitter_sensitivity(
            jit(lambda b: v2m(b, params["near"])),
            (b_y.y2 - b_y.y1),
            (b_y.x2 - b_y.x1),
            z,
            edges,
            cfg["v4"]["repeatability"]["jitter_px"],
        ),
    }
    # R6: refits on 80 % of the dHash clusters of the fit set
    cl = frame_clusters(cfg, frames)
    src = fit_y if cand_name == "YOLOFIT" else fit
    cl_ids = np.array(sorted(set(cl[f] for f in src.frame.unique())))
    ar6 = []
    for i in range(s_cfg["stability_fits"]):
        pick = set(
            np.random.RandomState(cfg["seed"] + i).choice(
                cl_ids, int(round(s_cfg["stability_frac"] * len(cl_ids))), replace=False
            )
        )
        sub = for_ref(src[src.frame.map(cl).isin(pick)], "near")
        P6 = geometry_params(sub, "near", classes)
        m6 = ResidualSVR(
            base_name,
            P6["G"],
            classes,
            cand.C,
            cand.epsilon,
            s_cfg["gamma"],
            cfg["filter"]["min_z_m"],
        ).fit(
            box_table(sub, cand_boxes if cand_name == "YOLOFIT" else "gt"),
            sub.z_near.to_numpy(),
        )
        ar6.append(float(np.mean(np.abs(m6.predict(b_y) - z) / z)))
    res["r6"] = dict(
        val_abs_rel_per_refit=ar6,
        mean=float(np.mean(ar6)),
        std=float(np.std(ar6, ddof=1)),
        n_refits=len(ar6),
        frac_of_clusters=s_cfg["stability_frac"],
        full_fit_abs_rel=ar_near[cand_name],
    )
    idx = np.random.RandomState(cfg["seed"]).choice(
        len(vm), min(s_cfg["latency_objects"], len(vm)), replace=False
    )
    one = [(b_y.iloc[[i]],) for i in idx]
    cand.predict_numpy(*one[0], cand_params)
    cand.predict(*one[0])  # warm-up
    res["latency_cpu"] = dict(
        numpy=timing_ms(lambda b: cand.predict_numpy(b, cand_params), one),
        sklearn=timing_ms(cand.predict, one),
        note="one object per call, features + SVR, this machine, single thread numpy/BLAS defaults",
    )

    # ---- figure
    names = [k for k in ROW_ORDER if k in res["ablation"]["near"]["yolo"]]
    ab = res["ablation"]["near"]["yolo"]
    fig, axs = plt.subplots(
        1, 2, figsize=(16, 6), gridspec_kw=dict(width_ratios=[1.2, 1])
    )
    est = np.array([ab[k]["abs_rel"]["est"] for k in names])
    err = np.array(
        [
            [
                ab[k]["abs_rel"]["est"] - ab[k]["abs_rel"]["lo"],
                ab[k]["abs_rel"]["hi"] - ab[k]["abs_rel"]["est"],
            ]
            for k in names
        ]
    ).T
    axs[0].barh(
        range(len(names)),
        est,
        xerr=err,
        capsize=3,
        color=["#d62728" if k == "V2-M" else "#1f77b4" for k in names],
    )
    axs[0].set_yticks(
        range(len(names)),
        [f"{k} ({cand_name})" if k == "YOLOFIT" else k for k in names],
    )
    axs[0].invert_yaxis()
    axs[0].set(
        xlabel="AbsRel vs near reference (fraction, 95 % frame bootstrap CI)",
        title=f"Val, YOLO boxes, n = {len(vm)}",
    )
    bins = [
        b
        for b in sorted(
            set(groups["distance_bin_m"]),
            key=lambda s: float(s.strip(">").split("-")[0]),
        )
    ]
    cand_pred = preds["near"]["yolo"][cand_name][0]
    for k, (lab, p, c) in enumerate(
        [
            ("V2-M", near_y["V2-M"][0], "#d62728"),
            (f"CAND = {cand_name}", cand_pred, "#1f77b4"),
        ]
    ):
        vals = [
            np.mean(
                np.abs(p - z)[groups["distance_bin_m"] == b]
                / z[groups["distance_bin_m"] == b]
            )
            for b in bins
        ]
        axs[1].bar(
            np.arange(len(bins)) + (k - 0.5) * 0.38, vals, 0.38, label=lab, color=c
        )
    axs[1].set_xticks(
        range(len(bins)),
        [f"{b}\n(n={int((groups['distance_bin_m'] == b).sum())})" for b in bins],
    )
    axs[1].set(
        xlabel="Distance bin of the near reference (m)",
        ylabel="AbsRel (fraction)",
        title="Error by distance",
    )
    axs[1].legend()
    fig.tight_layout()
    fig.savefig(run / "fig_ablation_and_distance.png", dpi=150)
    plt.close(fig)

    # ---- protocol
    dec = cfg["v4"]["decision"]
    cm, ind = cand_params, cfg["v4"]["independence"]
    proto = dict(
        locked_utc=pd.Timestamp.now("UTC").isoformat(),
        config_sha256=cfg["_sha256"],
        selected_on="Object Val (D2+D4), YOLO boxes, near reference; hyper-parameters on holdout",
        cand=dict(
            method=cand_name,
            base_features=base_name,
            feature_names=FEATURE_NAMES[base_name],
            target=("log(Z/Z_G)" if cand.kind == "log" else "Z"),
            hyperparameters=hyper,
            n_support_vectors=res["cand"]["n_support_vectors"],
            fit_set=(
                "train frames minus holdout, filtered objects, YOLO-matched boxes + detector class"
                if cand_name == "YOLOFIT"
                else "train frames minus holdout, filtered objects, GT boxes + GT class"
            ),
            fit_reference=cfg["v4"]["primary_reference"],
            files=dict(
                npz=dict(
                    path=str(npz.relative_to(PROJECT_DIR)).replace("\\", "/"),
                    sha256=sha256(npz),
                ),
                geometry=dict(
                    path=str(geo_json.relative_to(PROJECT_DIR)).replace("\\", "/"),
                    sha256=sha256(geo_json),
                ),
            ),
        ),
        comparator="V2-M",
        comparator_definition="class effective height H fitted against the near reference on the same fit set",
        selection_rule=dict(
            candidates=s_cfg["candidates"] + ["YOLOFIT"],
            rule="lowest Val AbsRel (near, YOLO boxes); a method with fewer features within tie_margin of the best wins",
            tie_margin=s_cfg["tie_margin"],
            val_abs_rel=ar_near,
            n_features=nfeat,
        ),
        primary_endpoint=dict(
            metric="AbsRel(CAND) - AbsRel(V2-M)",
            reference=cfg["v4"]["primary_reference"],
            detector=f"YOLOv10s + ByteTrack, IoU >= {cfg['yolo']['match_iou']}",
            bootstrap="cluster bootstrap over track ids",
            bootstrap_n=dec["bootstrap_n"],
            val_estimate=res["ablation"]["near"]["yolo"][cand_name]["paired_vs_V2-M"],
        ),
        gates=dict(
            G1=dict(rule="95 % CI of the primary endpoint lies entirely below 0"),
            G2=dict(
                rule="point estimate of the primary endpoint <= -g2_min_improvement",
                g2_min_improvement=dec["g2_min_improvement"],
            ),
            G3=dict(
                rule="CAND beats V2-M in at least g3_min_folds leave-one-day-out folds (days D1, D2, D4)",
                g3_min_folds=dec["g3_min_folds"],
            ),
            G4=dict(
                rule="RC(CAND) / RC(V2-M) <= g4_rc_ratio_max on Tracking tracks",
                g4_rc_ratio_max=dec["g4_rc_ratio_max"],
            ),
            G5=dict(
                rule="TTC MAE of CAND dist-diff <= TTC MAE of V2-M + g5_ttc_mae_margin_s",
                g5_ttc_mae_margin_s=dec["g5_ttc_mae_margin_s"],
            ),
            G6=dict(
                rule="p95 latency per object (numpy, CPU) <= g6_p95_ms_per_object",
                g6_p95_ms_per_object=dec["g6_p95_ms_per_object"],
                val_measured_p95_ms=res["latency_cpu"]["numpy"]["p95_ms"],
            ),
        ),
        secondary=[
            "AbsRel by distance bin",
            "AbsRel by class",
            "delta10 and signed bias",
            "center-reference table",
            "TTC MAE scale-change and dist-diff",
            "Warning+Critical recall",
            "R5 +-1/2 px sensitivity",
            "R6 refit stability",
        ],
        lodo_rule=(
            f"Tracking sequences with a near-duplicate frame share above {ind['max_dup_frame_share']} are excluded; if fewer than {ind['min_sequences']} "
            f"sequences or fewer than {ind['min_objects']} objects remain, leave-one-day-out on the Object benchmark becomes the primary evidence"
        ),
        confirmation_sequences=None,
    )
    pp = PROJECT_DIR / cfg["v4"]["protocol_path"] if args.lock_protocol else run / "protocol_v4_draft.json"
    pp.parent.mkdir(parents=True, exist_ok=True)
    assert not pp.exists(), f"{pp} exists: protocols are never overwritten"
    write_json(pp, proto, cfg)
    res["protocol"] = dict(path=str(pp), sha256=sha256(pp))
    write_json(run / "select_on_val.json", res, cfg, n_samples=len(vm))
    print("written to", run, "| protocol", pp)


if __name__ == "__main__":
    main()
