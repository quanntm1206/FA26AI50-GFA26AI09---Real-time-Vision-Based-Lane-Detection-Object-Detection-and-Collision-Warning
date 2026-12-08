"""Distance estimation on KITTI: B1 fixed prior, B2 DisNet, V1a learned prior (GT class), V1 learned prior (YOLO class).

Usage:
  python scripts/03_run_distance.py --eval-split val --boxes gt
  python scripts/03_run_distance.py --eval-split val --boxes yolo
The test split is locked: it needs --open-test and can be opened only once (outputs/TEST_OPENED.json).
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import latest_run, load_config, out_dir, path_of, write_json
from dtt.disnet import (
    class_mean_dims,
    make_features,
    predict,
    sample_weights,
    train_disnet,
)
from dtt.geometry import fit_effective_height, fit_fusion_weight, fuse, ground_plane_z, fixed_priors, learned_priors, lookup, z_from_height
from dtt.kitti_io import apply_filter, load_all_objects
from dtt.metrics import (
    all_metrics,
    bin_labels,
    bin_names,
    bootstrap_diff,
    bootstrap_mean,
    by_group,
    per_object_value,
)
from dtt.matching import greedy_match
from dtt.split import load_split

METRICS = ["abs_rel", "mae", "rmse", "delta10", "bias"]


def load_detections(cfg):
    """frame -> (boxes (M,4), kitti_class list). Only detections whose class maps to a KITTI class are kept."""
    d = path_of(cfg, "detections_cache")
    info = json.loads((d / "summary.json").read_text())
    assert (
        info["imgsz"] == cfg["yolo"]["imgsz"]
        and abs(info["conf"] - cfg["yolo"]["conf"]) < 1e-9
    ), "detection cache was made with different imgsz/conf than config.yaml"
    mapping = cfg["yolo_to_kitti"]
    out = {}
    for line in open(d / "raw_dets.jsonl", encoding="utf-8"):
        r = json.loads(line)
        dets = [x for x in r["dets"] if x["broad_class"] in mapping]
        boxes = np.array([x["bbox_xyxy_px"] for x in dets], float).reshape(-1, 4)
        out[r["sample_id"]] = (
            boxes,
            [mapping[x["broad_class"]] for x in dets],
            np.array([x["conf"] for x in dets]),
        )
    return out


def match_objects(objs, dets, iou_min):
    """One-to-one greedy matching per frame (highest IoU first, any class; see dtt/matching.py).
    Returns arrays: matched, iou, box, class."""
    n = len(objs)
    matched, ious = np.zeros(n, bool), np.zeros(n)
    boxes, classes = np.full((n, 4), np.nan), np.array([""] * n, dtype=object)
    pos = np.arange(n)
    for fr, rows in pd.Series(pos).groupby(objs.frame.to_numpy()):
        db, dc, _ = dets.get(fr, (np.zeros((0, 4)), [], None))
        k = rows.to_numpy()
        det_of, iou_of = greedy_match(objs.iloc[k][["x1", "y1", "x2", "y2"]].to_numpy(), db, iou_min)
        for kk, j, v in zip(k, det_of, iou_of):
            if j >= 0:
                matched[kk], ious[kk], boxes[kk], classes[kk] = True, v, db[j], dc[j]
    return matched, ious, boxes, classes


def check_test_lock(args, cfg):
    if args.eval_split != "test":
        return
    lock = path_of(cfg, "outputs") / "TEST_OPENED.json"
    if not args.open_test:
        sys.exit(
            "REFUSED: test split is locked. Pass --open-test once the method is frozen."
        )
    if lock.exists():
        sys.exit(
            f"REFUSED: test was already opened ({lock}). Delete that file manually if you really must reopen it."
        )
    lock.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        lock,
        {"opened_utc": datetime.now(timezone.utc).isoformat(), "boxes": args.boxes},
        cfg,
    )


def fit_on_train(cfg, df, kept):
    """Everything that is learned, all on `fit` = filtered objects of TRAIN frames minus holdout frames."""
    classes, edges = cfg["filter"]["classes"], cfg["distance_bins_m"]
    fit = kept[(kept.split == "train") & ~kept.holdout]
    hold = kept[(kept.split == "train") & kept.holdout]
    F = dict(
        dims=class_mean_dims(fit, classes),
        fixed=fixed_priors(cfg),
        learned=learned_priors(fit, classes),
    )
    # Every fitted quantity (class dims, learned prior, H_eff, w, DisNet) uses the same `fit` set:
    # filtered objects of train frames, holdout frames excluded. Holdout is used only for DisNet early stopping.
    F["h_eff"] = fit_effective_height(fit, classes)
    z_v2 = z_from_height(fit.fy, lookup(F["h_eff"], fit.type), fit.box_h)
    z_gp = ground_plane_z(
        fit.fy,
        fit.cy,
        fit.y2,
        cfg["camera_height_m"],
        cfg["horizon_offset_px"],
        cfg["gp_min_px"],
    )
    F["w"], F["w_curve"] = fit_fusion_weight(z_v2, z_gp, fit.Z.to_numpy())
    F["gp_valid_train"] = float(np.isfinite(z_gp).mean())

    def feats(o, box=None, cls=None):
        b = box if box is not None else o[["x1", "y1", "x2", "y2"]].to_numpy().T
        return make_features(
            b[0],
            b[1],
            b[2],
            b[3],
            o.img_w,
            o.img_h,
            cls if cls is not None else o.type,
            F["dims"],
        )

    F["feats"] = feats
    w_fit, F["cell_shares"] = sample_weights(
        fit.type.to_numpy(), fit.Z.to_numpy(), edges
    )
    F["models"] = []
    for seed in cfg["seeds_disnet"]:
        model, norm, hist = train_disnet(
            feats(fit),
            fit.Z.to_numpy(),
            w_fit,
            feats(hold),
            hold.Z.to_numpy(),
            cfg,
            seed,
        )
        F["models"].append((seed, model, norm, len(hist), min(hist)))
        print(
            f"DisNet seed {seed}: {len(hist)} epochs, best holdout AbsRel {min(hist):.4f}",
            flush=True,
        )
    F["n_fit"], F["n_hold"] = len(fit), len(hold)
    return F


def evaluate(cfg, F, kept, dets, split_name, mode):
    edges = cfg["distance_bins_m"]
    feats = F["feats"]
    ev = kept[kept.split == split_name].reset_index(drop=True)
    matched, iou, ybox, ycls = match_objects(ev, dets, cfg["yolo"]["match_iou"])
    n_filtered = len(ev)
    if mode == "yolo":
        keep = matched
        ev, matched, iou, ybox, ycls = (
            ev[keep].reset_index(drop=True),
            matched[keep],
            iou[keep],
            ybox[keep],
            ycls[keep],
        )
        box = ybox.T.astype(float)
    else:
        box = ev[["x1", "y1", "x2", "y2"]].to_numpy().T
    box_h = box[3] - box[1]
    gt_cls = ev.type.to_numpy()
    v1_cls = np.where(
        matched, ycls, gt_cls
    )  # detector class when it exists, otherwise the GT class (counted)
    z = ev.Z.to_numpy()
    z_v2 = z_from_height(ev.fy, lookup(F["h_eff"], v1_cls), box_h)
    z_gp = ground_plane_z(
        ev.fy,
        ev.cy,
        box[3],
        cfg["camera_height_m"],
        cfg["horizon_offset_px"],
        cfg["gp_min_px"],
    )
    pred = {
        "B1": [z_from_height(ev.fy, lookup(F["fixed"], gt_cls), box_h)],
        "B2": [
            predict(m, nm, feats(ev, box, gt_cls)) for _, m, nm, _, _ in F["models"]
        ],
        "V1a": [z_from_height(ev.fy, lookup(F["learned"], gt_cls), box_h)],
        "V1": [z_from_height(ev.fy, lookup(F["learned"], v1_cls), box_h)],
        "V2": [z_v2],
        "V3": [fuse(z_v2, z_gp, F["w"])],
    }
    # B2 = the 3 seed models scored separately (tables: mean +- std over seeds);
    # B2e = ONE ensemble prediction (mean of the 3 seeds' distances), scored once. pred_B2e in the CSV is this one.
    pred["B2e"] = [np.mean(pred["B2"], axis=0)]
    ev["bin"] = bin_labels(z, edges)
    ev["at_image_edge"] = (
        (box[0] <= cfg["edge_px"])
        | (box[1] <= cfg["edge_px"])
        | (box[2] >= ev.img_w - cfg["edge_px"])
        | (box[3] >= ev.img_h - cfg["edge_px"])
    )

    def table(group=None):
        """metrics per method; B2 = mean +- std over seeds; others single run."""
        out = {}
        for name, preds in pred.items():
            runs = [
                all_metrics(p, z) if group is None else by_group(p, z, group)
                for p in preds
            ]
            if group is None:
                out[name] = {
                    k: float(np.mean([r[k] for r in runs])) for k in METRICS
                } | {"n": runs[0]["n"]}
                if len(runs) > 1:
                    out[name].update(
                        {
                            k + "_std": float(np.std([r[k] for r in runs]))
                            for k in METRICS
                        }
                    )
            else:
                out[name] = {
                    g: {k: float(np.mean([r[g][k] for r in runs])) for k in METRICS}
                    | {"n": runs[0][g]["n"]}
                    for g in runs[0]
                }
        return out

    n_boot, seed = cfg["bootstrap"]["n"], cfg["seed"]
    mets = ["abs_rel", "mae", "delta10", "bias"]
    pov = {
        m: {
            k: np.mean([per_object_value(p, z, m) for p in v], axis=0)
            for k, v in pred.items()
        }
        for m in mets
    }
    chain = [
        ("V1a", "B1"),
        ("V1", "V1a"),
        ("V2", "V1"),
        ("V3", "V2"),
    ]  # each row adds ONE change
    other = [("B2", "B1"), ("V3", "B1"), ("V3", "B2"), ("V2", "B2")]
    diff = lambda a, b: bootstrap_diff(
        pov["abs_rel"][a], pov["abs_rel"][b], ev.frame, n_boot, seed
    )
    boot = {
        "ci95": {
            m: {k: bootstrap_mean(pov[m][k], ev.frame, n_boot, seed, m) for k in pred}
            for m in pov
        },
        "paired_diff_abs_rel_consecutive": {f"{a}-{b}": diff(a, b) for a, b in chain},
        "paired_diff_abs_rel_other": {f"{a}-{b}": diff(a, b) for a, b in other},
    }
    result = dict(
        eval_split=split_name,
        boxes=mode,
        counts=dict(
            filtered_gt_objects=n_filtered,
            evaluated=len(ev),
            frames=int(ev.frame.nunique()),
            yolo_match_rate=float(matched.mean())
            if mode == "gt"
            else len(ev) / n_filtered,
            yolo_matched_objects=int(matched.sum()),
            v1_class_fallback_to_gt=int((~matched).sum()),
            v1_class_differs_from_gt=int((v1_cls != gt_cls).sum()),
            v1_class_differs_pct=float((v1_cls != gt_cls).mean() * 100),
            gp_valid_pct=float(np.isfinite(z_gp).mean() * 100),
        ),
        priors=dict(
            fixed=F["fixed"],
            learned_median_h=F["learned"],
            effective_h_V2=F["h_eff"],
            class_mean_dims_HWL=F["dims"],
        ),
        v3=dict(
            w=F["w"],
            w_curve_train_abs_rel=F["w_curve"],
            gp_valid_train_share=F["gp_valid_train"],
            camera_height_m=cfg["camera_height_m"],
            horizon_offset_px=cfg["horizon_offset_px"],
            gp_min_px=cfg["gp_min_px"],
        ),
        overall=table(),
        per_class=table(gt_cls),
        per_distance_bin=table(ev.bin.to_numpy()),
        bootstrap=boot,
        disnet=dict(
            seeds=[m[0] for m in F["models"]],
            epochs_run=[m[3] for m in F["models"]],
            best_holdout_abs_rel=[m[4] for m in F["models"]],
            n_train_fit=F["n_fit"],
            n_holdout=F["n_hold"],
            weight_cells=F["cell_shares"],
        ),
        note="B1/B2/V1a use the GT class; V1/V2/V3 use the detector class (GT class if no detector match). "
        "V2 = effective-height prior; V3 = V2 fused with ground-plane distance (one scalar w). "
        "yolo mode: only objects with a YOLO box IoU>=match_iou are evaluated, box = YOLO box.",
    )
    csv = pd.DataFrame(
        dict(
            frame=ev.frame,
            obj_idx=ev.idx,
            gt_class=gt_cls,
            yolo_class=np.where(matched, ycls, ""),
            gt_z=z,
            box_h=box_h,
            truncated=ev.truncated,
            occluded=ev.occluded,
            at_image_edge=ev.at_image_edge,
            yolo_iou=iou,
            gt_x1=ev.x1,
            gt_y1=ev.y1,
            gt_x2=ev.x2,
            gt_y2=ev.y2,
            box_x1=box[0],
            box_y1=box[1],
            box_x2=box[2],
            box_y2=box[3],
            z_gp=z_gp,
        )
    )
    for name, preds in pred.items():
        if name == "B2":
            for (s, *_), p in zip(F["models"], preds):
                csv[f"pred_B2_seed{s}"] = p
        else:
            csv[f"pred_{name}"] = preds[0]
    return result, csv


METHOD_ROWS = [
    ("B1", "fixed textbook height, GT class"),
    ("V1a", "+ learned median dims.h prior"),
    ("V1", "+ detector (YOLO) class"),
    ("V2", "+ effective-height prior (box-based)"),
    ("V3", "+ ground-plane fusion"),
    ("B2", "reference: DisNet, mean+-std of 3 seeds (used in tables)"),
    ("B2e", "reference: DisNet, ensemble mean of 3 seeds"),
]
PREV = {"V1a": "B1", "V1": "V1a", "V2": "V1", "V3": "V2"}


def ablation_markdown(results: dict) -> str:
    out = []
    for mode, r in results.items():
        ci, d = (
            r["bootstrap"]["ci95"],
            r["bootstrap"]["paired_diff_abs_rel_consecutive"],
        )
        c = r["counts"]
        out += [
            f"## {r['eval_split']} - boxes: {mode} (n = {c['evaluated']})",
            "",
            f"V3 weight w = {r['v3']['w']:.2f} (1 = pure V2); ground-plane valid on {c['gp_valid_pct']:.1f}% of objects.",
            "",
            "| Method | Change | AbsRel [95% CI] | MAE (m) | delta10 | Bias | dAbsRel vs previous row [95% CI] |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, what in METHOD_ROWS:
            o, a, dd = r["overall"][name], ci["abs_rel"][name], ""
            if name in PREV:
                x = d[f"{name}-{PREV[name]}"]
                dd = f"{x['est']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
            out.append(
                f"| {name} | {what} | {o['abs_rel']:.4f} [{a['lo']:.4f}, {a['hi']:.4f}] | {o['mae']:.3f} | "
                f"{o['delta10']:.3f} | {o['bias']:+.3f} | {dd} |"
            )
        for title, key in [
            ("class", "per_class"),
            ("distance bin (m)", "per_distance_bin"),
        ]:
            out += [
                "",
                f"AbsRel / signed bias per {title}:",
                "",
                f"| {title} | n | V1 | V2 | V3 |",
                "|---|---|---|---|---|",
            ]
            for g, m in r[key]["V1"].items():
                cells = " | ".join(
                    f"{r[key][k][g]['abs_rel']:.3f} / {r[key][k][g]['bias']:+.3f}"
                    for k in ("V1", "V2", "V3")
                )
                out.append(f"| {g} | {m['n']} | {cells} |")
        out.append("")
    return "\n".join(out)


def save_weights_figure(run, cell_shares):
    cells = sorted(cell_shares)
    fig, ax = plt.subplots(figsize=(14, 5.5))
    xs = np.arange(len(cells))
    ax.bar(
        xs - 0.2,
        [100 * cell_shares[c]["share_before"] for c in cells],
        0.4,
        label="before weighting",
        color="#7f7f7f",
    )
    ax.bar(
        xs + 0.2,
        [100 * cell_shares[c]["share_after"] for c in cells],
        0.4,
        label="after weighting (1/sqrt(freq))",
        color="#1f77b4",
    )
    ax.set_xticks(xs, cells, rotation=70, ha="right")
    ax.set_xlabel("Cell = class | distance bin (m)")
    ax.set_ylabel("Effective share of training loss (%)")
    ax.set_title("DisNet training weights: effective share per (class, distance) cell")
    ax.legend()
    fig.tight_layout()
    fig.savefig(run / "fig_weights_before_after.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-split", choices=["val", "test"], required=True)
    ap.add_argument("--boxes", choices=["gt", "yolo", "both"], required=True)
    ap.add_argument("--open-test", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    check_test_lock(args, cfg)

    split = load_split(latest_run(cfg, "split") / "split.json")
    df = load_all_objects(cfg)
    df["split"] = df.frame.map(lambda f: split[f]["split"])
    df["holdout"] = df.frame.map(lambda f: split[f]["holdout"])
    kept = apply_filter(df, cfg)
    F = fit_on_train(cfg, df, kept)
    dets = load_detections(cfg)

    print(
        "H_eff vs median dims.h per class:",
        {c: (round(F["h_eff"][c], 3), round(F["learned"][c], 3)) for c in F["h_eff"]},
    )
    print(
        "V3 w =",
        F["w"],
        "| ground-plane valid on train:",
        round(F["gp_valid_train"], 3),
    )
    results = {}
    for mode in ["gt", "yolo"] if args.boxes == "both" else [args.boxes]:
        result, csv = evaluate(cfg, F, kept, dets, args.eval_split, mode)
        results[mode] = result
        run = out_dir(cfg, f"distance_{args.eval_split}_{mode}")
        write_json(run / "distance.json", result, cfg, n_samples=len(csv))
        write_json(
            run / "priors_eff.json",
            {
                "priors": F["h_eff"],
                "fitted_on": "train frames minus holdout, filtered objects; "
                "H_eff = median(gt_z * box_h / f_y)",
            },
            cfg,
            n_samples=F["n_fit"],
        )
        csv.to_csv(run / "per_object.csv", index=False)
        save_weights_figure(run, F["cell_shares"])
        print("written to", run)
        print(json.dumps(result["counts"]))
        print(
            f"{'method':6s} {'AbsRel':>8s} {'MAE':>8s} {'RMSE':>8s} {'d10':>8s} {'bias':>8s}  n"
        )
        for k, m in result["overall"].items():
            s = " ".join(f"{m[x]:8.4f}" for x in METRICS)
            print(f"{k:6s} {s}  {m['n']}")
    if args.boxes == "both":
        run = out_dir(cfg, f"ablation_{args.eval_split}")
        write_json(
            run / "ablation.json",
            {"modes": results},
            cfg,
            n_samples=sum(r["counts"]["evaluated"] for r in results.values()),
        )
        (run / "ablation.md").write_text(ablation_markdown(results), encoding="utf-8")
        print("ablation written to", run)


if __name__ == "__main__":
    main()
