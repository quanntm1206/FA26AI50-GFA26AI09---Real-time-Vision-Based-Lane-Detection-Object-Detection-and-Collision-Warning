"""v7 analysis-only access #3b to Test D3 (approved by the user 2026-11-06). Nothing is selected or changed.

  /d/adas_work/.venv/Scripts/python.exe scripts/57_test3_analysis.py --analysis-access

Order: (1) re-train the near-fit DisNet (B2e, 3 seeds, recipe of 12b) on train-D1-minus-holdout and check it reproduces the
stored Val predictions; (2) write outputs/TEST_ANALYSIS_3b.json; (3) read D3 and score, with the parameters frozen in
protocols/protocol_v6.json: standard metrics for B1, V2, V2-M, FUc, F3c, B2e (YOLO and GT boxes, by bin / class /
difficulty), simultaneous CIs over the 12 candidates vs V2-M (max-|t| bootstrap and Bonferroni), per-object CSV."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import fit_set, for_ref, frame_clusters, load_audit_objects, load_script
from dtt.config import (
    PROJECT_DIR,
    latest_run,
    load_config,
    out_dir,
    path_of,
    write_json,
)
from dtt.disnet import (
    class_mean_dims,
    make_features,
    predict,
    sample_weights,
    train_disnet,
)
from dtt.fm_depth import DepthModel, roi_columns
from dtt.testlock import refusal
from dtt.v6 import (
    CANDIDATES,
    box_rows,
    cues,
    detections,
    match_dets,
    methods,
    test_objects,
)

LOCK = "TEST_ANALYSIS_3b.json"
VAL_MATCH_TOL = 0.02  # max relative difference of re-trained DisNet vs stored Val predictions (GPU/CPU nondeterminism)


def train_b2e(cfg):
    kept, frames, _ = load_audit_objects(cfg)
    classes, edges = cfg["filter"]["classes"], cfg["distance_bins_m"]
    fit, hold = (
        for_ref(fit_set(kept), "near"),
        for_ref(kept[(kept.split == "train") & kept.holdout], "near"),
    )
    dims = class_mean_dims(fit_set(kept), classes)
    feats = lambda o, box, cls: make_features(
        box[0], box[1], box[2], box[3], o.img_w, o.img_h, cls, dims
    )  # noqa: E731
    gt_box = lambda o: o[["x1", "y1", "x2", "y2"]].to_numpy().T  # noqa: E731
    w, _ = sample_weights(fit.type.to_numpy(), fit.z_near.to_numpy(), edges)
    models = [
        train_disnet(
            feats(fit, gt_box(fit), fit.type),
            fit.z_near.to_numpy(),
            w,
            feats(hold, gt_box(hold), hold.type),
            hold.z_near.to_numpy(),
            cfg,
            s,
        )[:2]
        for s in cfg["seeds_disnet"]
    ]
    val = kept[kept.split == "val"]
    stored = pd.read_csv(
        latest_run(cfg, "disnet_reference") / "disnet_val_predictions.csv",
        dtype={"frame": str},
    )
    st = stored[(stored.ref == "near") & (stored.boxes == "gt")].set_index(
        ["frame", "obj_idx"]
    )
    st = st.loc[list(zip(val.frame, val.idx))]
    seeds = [f"pred_seed{s}" for s in cfg["seeds_disnet"]]
    new = np.mean(
        [predict(m, n, feats(val, gt_box(val), val.type)) for m, n in models], axis=0
    )
    rel = (
        np.abs(new - st[seeds].mean(axis=1).to_numpy())
        / st[seeds].mean(axis=1).to_numpy()
    )
    check = dict(
        median_rel_diff=float(np.median(rel)),
        p95_rel_diff=float(np.percentile(rel, 95)),
        n=int(len(rel)),
    )
    assert check["p95_rel_diff"] < VAL_MATCH_TOL, (
        f"re-trained DisNet does not reproduce the Val predictions: {check}"
    )

    def b2e(o, boxes):
        box = (
            gt_box(o) if boxes == "gt" else o[["yx1", "yy1", "yx2", "yy2"]].to_numpy().T
        )
        return np.mean(
            [predict(m, n, feats(o, box, o.type)) for m, n in models], axis=0
        )  # GT class, as B2

    return b2e, check


def simultaneous_ci(ab, base, clusters, n_b, seed, names):
    """Paired cluster bootstrap of mean(ab[k]) - mean(ab[base]) for every k; max-|t| simultaneous 95 % CI and Bonferroni."""
    uniq, inv = np.unique(clusters, return_inverse=True)
    cnt = np.bincount(inv).astype(float)
    sums = {k: np.bincount(inv, weights=ab[k] - ab[base]) for k in names}
    pick = np.random.RandomState(seed).randint(0, len(uniq), size=(n_b, len(uniq)))
    den = cnt[pick].sum(1)
    boot = {k: sums[k][pick].sum(1) / den for k in names}
    est = {k: float(sums[k].sum() / cnt.sum()) for k in names}
    se = {k: float(boot[k].std(ddof=1)) for k in names}
    tmax = np.max(
        np.abs(np.column_stack([(boot[k] - est[k]) / se[k] for k in names])), axis=1
    )
    c = float(np.percentile(tmax, 95))
    a = 0.05 / len(names)
    return dict(
        n_comparisons=len(names),
        max_t_critical=c,
        n_clusters=int(len(uniq)),
        per_method={
            k: dict(
                est=est[k],
                se=se[k],
                simultaneous=[est[k] - c * se[k], est[k] + c * se[k]],
                bonferroni=[
                    float(np.percentile(boot[k], 100 * a / 2)),
                    float(np.percentile(boot[k], 100 * (1 - a / 2))),
                ],
                marginal=[
                    float(np.percentile(boot[k], 2.5)),
                    float(np.percentile(boot[k], 97.5)),
                ],
            )
            for k in names
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-access", action="store_true")
    args = ap.parse_args()
    if not args.analysis_access:
        sys.exit("REFUSED: pass --analysis-access")
    cfg = load_config()
    v6 = cfg["v6"]
    lock = path_of(cfg, "outputs") / LOCK
    if lock.exists():
        sys.exit(f"REFUSED: {LOCK} exists")
    proto = json.loads((PROJECT_DIR / v6["protocol_path"]).read_text())
    std = load_script("60_v7_analysis.py").std_metrics
    print(
        "training B2e (near) and checking it against the stored Val predictions ...",
        flush=True,
    )
    b2e, check = train_b2e(cfg)
    print("B2e Val check:", check, flush=True)

    from dtt.split import load_split

    split = load_split(latest_run(cfg, "split") / "split.json")
    frames = sorted(f for f, v in split.items() if v["split"] == "test")
    lock.write_text(
        json.dumps(
            dict(
                opened_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                access="3b analysis-only (no selection, no change)",
                approved="user, 2026-11-06",
                head=__import__("dtt.config", fromlist=["git_state"]).git_state(),
                test_frames_sha256=hashlib.sha256(
                    "\n".join(frames).encode()
                ).hexdigest(),
                protocol=v6["protocol_path"],
                b2e_val_check=check,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print("analysis access logged:", lock, flush=True)

    kept, frames_t = test_objects(cfg)
    assert frames_t == frames
    det = detections(cfg, frames)
    cols = roi_columns(v6["fm_rois"], v6["fm_percentiles"])
    det_fm, gt_fm, _ = load_script("50_fm_cache.py").run_frames(
        cfg, DepthModel(cfg), frames, det, kept
    )
    det = det.merge(det_fm, on=["frame", "det_idx"], how="left")
    objs = match_dets(kept, det, cfg["yolo"]["match_iou"])
    on = objs[objs.matched & objs.near_ok].reset_index(drop=True)
    z = on.z_near.to_numpy()
    cl = on.frame.map(frame_clusters(cfg, frames)).to_numpy()
    prm = proto["params"]
    Q, P = (
        dict(H=prm["H"], fm_col=prm["fm_col"], ss_min=prm["ss_min"]),
        prm["cue_params"],
    )
    asis = json.loads(
        (latest_run(cfg, "distance_val_yolo") / "priors_eff.json").read_text()
    )["priors"]
    b1 = cfg["prior_fixed_h"]
    n_b, seed = v6["decision"]["bootstrap_n"], cfg["seed"]
    edges = [0, 10, 20, 40, 60, 1e9]
    res, per_obj = (
        {},
        on[
            ["frame", "idx", "type", "ycls", "occluded", "truncated", "z_near", "Z"]
        ].copy(),
    )
    for boxes in ("yolo", "gt"):
        b = box_rows(on, boxes, gt_fm, det_fm, cols)
        m = methods(cues(b, det, Q, cfg), P)
        h = (b.y2 - b.y1).to_numpy(float)
        m["V2"] = b.fy.to_numpy(float) * np.array([asis[c] for c in b.cls]) / h
        m["B1"] = b.fy.to_numpy(float) * np.array([b1[c] for c in b.cls]) / h
        m["B2e"] = b2e(on, boxes)
        for k, p in m.items():
            per_obj[f"{boxes}_{k}"] = p
        bins = np.digitize(z, edges[1:-1])
        cls = b.cls.to_numpy()
        hh = (on.y2 - on.y1).to_numpy()
        diff = np.where(
            (hh >= 40)
            & (on.occluded.to_numpy() == 0)
            & (on.truncated.to_numpy() <= 0.15),
            "easy",
            "moderate",
        )
        res[boxes] = {
            k: dict(
                all=std(p, z, cl, n_b, seed),
                by_bin={
                    f"{edges[i]}-{edges[i + 1]:g}": std(
                        p[bins == i], z[bins == i], cl[bins == i], 2000, seed
                    )
                    for i in range(len(edges) - 1)
                    if (bins == i).sum() >= 20
                },
                by_class={
                    c: std(p[cls == c], z[cls == c], cl[cls == c], 2000, seed)
                    for c in sorted(set(cls))
                    if (cls == c).sum() >= 20
                },
                by_difficulty={
                    d: std(p[diff == d], z[diff == d], cl[diff == d], 2000, seed)
                    for d in ("easy", "moderate")
                    if (diff == d).sum() >= 20
                },
            )
            for k, p in m.items()
            if k in ("B1", "V2", "V2-M", "FUc", "F3c", "B2e")
        }
        ab = {k: np.abs(p - z) / z for k, p in m.items()}
        res[boxes]["simultaneous_vs_V2M"] = simultaneous_ci(
            ab, "V2-M", cl, n_b, seed, CANDIDATES
        )
        print(
            boxes,
            {
                k: round(v["all"]["abs_rel"]["est"], 4)
                for k, v in res[boxes].items()
                if "all" in v
            },
            flush=True,
        )
    run = out_dir(cfg, "test3_analysis")
    per_obj.to_csv(run / "test3_per_object.csv", index=False, float_format="%.5f")
    s = res["yolo"]["simultaneous_vs_V2M"]["per_method"]["FUc"]
    print(
        "FUc - V2-M (YOLO):",
        {k: s[k] for k in ("est", "marginal", "bonferroni", "simultaneous")},
    )
    write_json(
        run / "test3_analysis.json",
        dict(
            access=LOCK,
            b2e_val_check=check,
            n=int(len(z)),
            n_clusters=int(len(set(cl))),
            results=res,
            note="B2e uses the GT class for YOLO boxes, as B2 everywhere",
        ),
        cfg,
        n_samples=len(z),
        seed=seed,
    )
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
