"""v11 step 1: baselines on the KITTI Object 3DOP split under the DistFormer protocol. Everything is fitted on TRAIN only.

  /d/adas_work/.venv/Scripts/python.exe scripts/91_v11_baselines.py --eval-split train   # debug: in-sample, never reads val labels
  /d/adas_work/.venv/Scripts/python.exe scripts/91_v11_baselines.py --eval-split val     # needs VAL_OPENED_v11_step1.json + committed protocol

All settings come from protocols/protocol_v11.json (locked and committed before val is opened). With --eval-split val the script
refuses unless the lock file exists, the working tree is clean, and the protocol and the code files named in it still hash the same.
Output: outputs/<utc>_v11_baselines/{results.json, results.md}."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import load_script
from dtt.config import PROJECT_DIR, load_config, out_dir, path_of
from dtt.disnet import (
    class_mean_dims,
    make_features,
    predict,
    sample_weights,
    train_disnet,
)
from dtt.kitti_io import image_size, read_calib
from dtt.split import dup_components
from dtt.v11 import baselines as B
from dtt.v6 import match_dets

PROTOCOL = PROJECT_DIR / "protocols" / "protocol_v11.json"
LOCK = PROJECT_DIR / "VAL_OPENED_v11_step1.json"
DISNET_MIN_Z_M = 0.5  # B5: an MLP regressor can output <=0; clamped to this floor (count reported in coverage.disnet_clipped)
CLIPPED = {}
FIT_CLASSES = ["Car", "Van", "Truck", "Tram", "Pedestrian", "Cyclist"]


def git(*a):
    return subprocess.run(
        ["git", *a], cwd=PROJECT_DIR, capture_output=True, text=True, check=True
    ).stdout


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def preflight_val(proto):
    commit = git(
        "log", "-1", "--format=%H", "--", "protocols/protocol_v11.json"
    ).strip()
    why = None if LOCK.exists() else "VAL_OPENED_v11_step1.json missing: write and commit it first"
    dirty = [
        l
        for l in git("status", "--porcelain").splitlines()
        if l.strip() and not l.startswith("?? .claude/")
    ]
    if not why and dirty:
        why = "working tree not clean: " + "; ".join(dirty)
    if not why and not git("log", "-1", "--format=%H", "--", LOCK.name).strip():
        why = "lock file not committed"
    if not why and not commit:
        why = "protocol not committed"
    if not why:
        for rel, h in proto["code_sha256"].items():
            if sha256(PROJECT_DIR / rel) != h:
                why = f"{rel} changed since the protocol was locked"
    if why:
        sys.exit("REFUSED: " + why)
    return commit


# ------------------------------------------------------------------ tables
def frame_table(obj_dir: Path, frames) -> pd.DataFrame:
    rows = []
    for f in frames:
        c = read_calib(obj_dir / "calib" / f"{f}.txt")
        w, h = image_size(obj_dir / "image_2" / f"{f}.png")
        rows.append(dict(frame=f, fy=c["fy"], cy=c["cy"], cx=c["cx"], img_w=w, img_h=h))
    return pd.DataFrame(rows)


def load_objects(proto, cfg):
    d = PROJECT_DIR / proto["data"]["gt_run"] / "objects.csv"
    assert sha256(d) == proto["data"]["objects_csv_sha256"], (
        "objects.csv differs from the protocol"
    )
    df = pd.read_csv(d, dtype={"image_id": str})
    df = df.rename(columns={"image_id": "frame"})
    ft = frame_table(path_of(cfg, "kitti_object_v11"), sorted(df.frame.unique()))
    df = df.merge(ft, on="frame", how="left")
    df["box_h"], df["box_w"] = df.y2 - df.y1, df.x2 - df.x1
    return df


def detection_table(cfg, ft: pd.DataFrame) -> pd.DataFrame:
    dets = load_script("03_run_distance.py").load_detections(cfg)
    cal = ft.set_index("frame")
    rows = []
    for f, (boxes, cls, conf) in dets.items():
        if f not in cal.index:
            continue
        for i, (b, c, s) in enumerate(zip(boxes, cls, conf)):
            rows.append(
                dict(
                    frame=f,
                    det_idx=i,
                    x1=b[0],
                    y1=b[1],
                    x2=b[2],
                    y2=b[3],
                    cls=c,
                    conf=float(s),
                )
            )
    det = pd.DataFrame(rows)
    return det.merge(ft[["frame", "fy", "cy", "img_h"]], on="frame", how="left")


def image_clusters(proto, frames_by_split, hamming_max):
    """frame -> dHash near-duplicate cluster id, computed inside each split (hash files of the step-0 run, order = split file order)."""
    out = {}
    for split, frames in frames_by_split.items():
        h = np.load(PROJECT_DIR / proto["data"]["gt_run"] / f"dhash_object_{split}.npy")
        assert len(h) == len(frames)
        out[split] = dict(zip(frames, dup_components(h, hamming_max).tolist()))
    return out


def fit_population(tr: pd.DataFrame, cfg, ref: str) -> pd.DataFrame:
    """Train rows used to FIT priors / cues / DisNet: the project cleaning filter (config.yaml filter) on the 6 fitted classes, GT boxes;
    reference 'near' also needs z_near >= min_z, reference 'lidar' needs a LiDAR distance."""
    f = cfg["filter"]
    m = (
        tr.type.isin(FIT_CLASSES)
        & (tr.box_h >= f["min_box_h_px"])
        & (tr.occluded <= f["max_occluded"])
        & (tr.truncated <= f["max_truncated"])
        & (tr.Z >= f["min_z_m"])
    )
    m &= (
        (tr.z_near >= f["min_z_m"])
        if ref == "near"
        else ((tr.n_points >= 1) & (tr.lidar_p10 > 0))
    )
    return tr[m].reset_index(drop=True)


# ------------------------------------------------------------------ fitting (train only)
def fit_all(proto, cfg, tr, det_tr, clusters_tr):
    mp = proto["methods"]
    iou = cfg["yolo"]["match_iou"]
    fit = {}
    pop = {
        "near": fit_population(tr, cfg, "near"),
        "lidar": fit_population(tr, cfg, "lidar"),
    }
    zcol = {"near": "z_near", "lidar": "lidar_p10"}
    # YOLO-matched train objects (matching against the project-filtered, near-valid train objects, as scripts/52_select_v6.py)
    base = fit_population(tr, cfg, "near")
    mt = match_dets(base, det_tr, iou)
    mt = mt[mt.matched].reset_index(drop=True)
    ybox = pd.DataFrame(
        dict(
            x1=mt.yx1,
            y1=mt.yy1,
            x2=mt.yx2,
            y2=mt.yy2,
            cls=mt.ycls,
            fy=mt.fy,
            cy=mt.cy,
            img_h=mt.img_h,
        )
    )
    for ref in ("near", "lidar"):
        H = B.fit_class_height(pop[ref], zcol[ref], FIT_CLASSES)
        off = B.gp_offsets(
            det_tr, H, cfg, mp["FUc"]["min_dets_per_camera"], mp["FUc"]["min_box_h_px"]
        )
        ok = (
            np.ones(len(mt), bool)
            if ref == "near"
            else ((mt.n_points >= 1) & (mt.lidar_p10 > 0)).to_numpy()
        )
        P = B.fit_fuc(ybox[ok], mt[zcol[ref]].to_numpy()[ok], H, off, cfg)
        fit[ref] = dict(
            H=H, offsets=off, cue_params=P, n_pop=len(pop[ref]), n_cue_fit=int(ok.sum())
        )
    # DisNet B2e: 3 seeds, target = reference distance, holdout = whole dHash clusters of TRAIN images
    edges, dn = cfg["distance_bins_m"], mp["disnet"]
    for ref in ("near", "lidar"):
        p = pop[ref]
        hold = B.holdout_by_cluster(
            p.frame.map(clusters_tr).to_numpy(), dn["holdout_frac"], dn["holdout_seed"]
        )
        f, h = p[~hold], p[hold]
        dims = class_mean_dims(f, FIT_CLASSES)
        feats = lambda o: make_features(
            o.x1, o.y1, o.x2, o.y2, o.img_w, o.img_h, o.type, dims
        )  # noqa: E731
        w, _ = sample_weights(f.type.to_numpy(), f[zcol[ref]].to_numpy(), edges)
        models, logs = [], {}
        for seed in dn["seeds"]:
            model, norm, hist = train_disnet(
                feats(f),
                f[zcol[ref]].to_numpy(),
                w,
                feats(h),
                h[zcol[ref]].to_numpy(),
                cfg,
                seed,
            )
            models.append((model, norm))
            logs[str(seed)] = dict(
                epochs=len(hist), best_holdout_abs_rel=float(min(hist))
            )
            print(
                f"DisNet {ref} seed {seed}: {len(hist)} epochs, best holdout AbsRel {min(hist):.4f}",
                flush=True,
            )
        fit[ref]["disnet"] = dict(
            models=models, dims=dims, log=logs, n_fit=len(f), n_holdout=len(h)
        )
    return fit


# ------------------------------------------------------------------ predictions
def predict_methods(rows: pd.DataFrame, box: pd.DataFrame, fit, cfg) -> dict:
    """All methods for `rows` (object rows) given the box used (x1..y2, cls). B2e/B2e-L use the GT class (recipe of B2)."""
    h = (box.y2 - box.y1).to_numpy(float)
    fy = rows.fy.to_numpy(float)
    b = box.assign(
        fy=rows.fy.to_numpy(), cy=rows.cy.to_numpy(), img_h=rows.img_h.to_numpy()
    )
    out = {
        "B1": B.height_z(fy, h, box.cls, cfg["prior_fixed_h"]),
        "V2-M": B.height_z(fy, h, box.cls, fit["near"]["H"]),
        "V2-M-L": B.height_z(fy, h, box.cls, fit["lidar"]["H"]),
        "FUc": B.apply_fuc(
            b, fit["near"]["H"], fit["near"]["offsets"], fit["near"]["cue_params"], cfg
        ),
        "FUc-L": B.apply_fuc(
            b,
            fit["lidar"]["H"],
            fit["lidar"]["offsets"],
            fit["lidar"]["cue_params"],
            cfg,
        ),
    }
    for name, ref in (("B2e", "near"), ("B2e-L", "lidar")):
        d = fit[ref]["disnet"]
        x = make_features(
            box.x1, box.y1, box.x2, box.y2, rows.img_w, rows.img_h, rows.type, d["dims"]
        )
        raw = np.mean([predict(m, n, x) for m, n in d["models"]], axis=0)
        CLIPPED[name] = CLIPPED.get(name, 0) + int((raw < DISNET_MIN_Z_M).sum())
        out[name] = np.maximum(raw, DISNET_MIN_Z_M)
    for k, v in out.items():
        assert np.isfinite(v).all() and (v > 0).all(), (
            f"{k}: non-finite or non-positive prediction"
        )
    return out


# ------------------------------------------------------------------ evaluation
def eval_cell(preds, gt, clusters, methods, cls, nb, seed, full: bool):
    """Per method: point metrics + CI (all metrics when `full`, else AbsRel only)."""
    res = {}
    for m in methods:
        ci = B.cluster_ci(
            preds[m],
            gt,
            clusters,
            nb,
            seed,
            metrics=B.METRICS if full else ("abs_rel",),
        )
        res[m] = dict(point=B.point_metrics(preds[m], gt), ci=ci)
    return res


def evaluate(
    proto, rows, preds, gt_def, boxes_name, clusters, methods, nb, seed, paired_pairs
):
    """rows/preds: distformer-population rows (matched only for yolo). Returns {filter: {...}} for one (box, gt) cell family."""
    gtcol = proto["gt_definitions"][gt_def]["column"]
    valid = np.ones(len(rows), bool)
    if gt_def == "near_face":
        valid &= (
            rows.z_near >= proto["gt_definitions"]["near_face"]["min_z_m"]
        ).to_numpy()
    out = {}
    for fname, fdef in proto["filters"].items():
        sel = valid & rows.type.isin(fdef["classes"]).to_numpy() & (rows.truncated <= fdef.get("max_truncated", 1.0)).to_numpy()
        r, gt, cl = rows[sel], rows[gtcol].to_numpy()[sel], clusters[sel]
        p = {m: preds[m][sel] for m in methods}
        cell = dict(n=int(sel.sum()), n_clusters=int(len(np.unique(cl))))
        cell["overall"] = eval_cell(p, gt, cl, methods, None, nb, seed, True)
        cell["per_class"], cell["per_bin"] = {}, {}
        for c in sorted(r.type.unique()):
            mk = (r.type == c).to_numpy()
            if len(fdef["classes"]) > 1 and mk.sum() > 0:
                cell["per_class"][c] = dict(
                    n=int(mk.sum()),
                    **{
                        "methods": eval_cell(
                            {m: p[m][mk] for m in methods},
                            gt[mk],
                            cl[mk],
                            methods,
                            None,
                            nb,
                            seed,
                            False,
                        )
                    },
                )
        bn = B.bin_of(gt)
        for b in B.BIN_NAMES:
            mk = bn == b
            if mk.sum() > 0:
                cell["per_bin"][b] = dict(
                    n=int(mk.sum()),
                    methods=eval_cell(
                        {m: p[m][mk] for m in methods},
                        gt[mk],
                        cl[mk],
                        methods,
                        None,
                        nb,
                        seed,
                        False,
                    ),
                )
        cell["paired"] = {
            f"{a} - {b}": B.paired_ci(
                p[a], p[b], gt, cl, nb, seed, metrics=("abs_rel", "rmse", "d1")
            )
            for a, b in paired_pairs
        }
        out[fname] = cell
    return out


def fmt_ci(ci, nd=4):
    return f"{ci['est']:.{nd}f} [{ci['lo']:.{nd}f}, {ci['hi']:.{nd}f}]"


def table(cell_overall, methods, nd=4) -> list:
    L = [
        "| method | n | AbsRel [CI95] | SqRel | RMSE (m) | RMSElog | median AbsRel | d<1.25 | d<1.25^2 | d<1.25^3 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in methods:
        c, p = cell_overall[m]["ci"], cell_overall[m]["point"]
        L.append(
            f"| {m} | {p['n']} | {fmt_ci(c['abs_rel'], nd)} | {c['sq_rel']['est']:.3f} | {c['rmse']['est']:.3f} | {c['rmse_log']['est']:.4f} | {p['med_abs_rel']:.4f} | "
            f"{c['d1']['est']:.4f} | {c['d2']['est']:.4f} | {c['d3']['est']:.4f} |"
        )
    return L


def render_md(res, proto) -> str:
    methods = proto["methods"]["report_order"]
    L = [
        f"# v11 step 1 baselines ({res['meta']['eval_split']} split, {res['meta']['utc']})",
        "",
        f"protocol commit `{res['meta']['protocol_commit']}`, code HEAD `{res['meta']['head']}`. Fit = TRAIN only. "
        f"Bootstrap: unit = dHash image cluster, {proto['bootstrap']['n_resamples']} resamples, seed {proto['bootstrap']['seed']}. "
        "L = fitted to the LiDAR-p10 reference (secondary; the primary methods are fitted to the near face).",
        "",
    ]
    for box in ("gt", "yolo"):
        for gt_def in proto["gt_definitions"]:
            for fname in proto["filters"]:
                c = res["results"][box][gt_def][fname]
                L += [
                    f"## boxes={box}, GT={gt_def}, filter={fname} (n={c['n']}, clusters={c['n_clusters']})",
                    "",
                ]
                L += table(c["overall"], methods) + [""]
                if c["per_class"]:
                    L += [
                        "Per class, AbsRel [CI95]:",
                        "",
                        "| class | n | " + " | ".join(methods) + " |",
                        "|---|---|" + "---|" * len(methods),
                    ]
                    for k, v in c["per_class"].items():
                        L.append(
                            f"| {k} | {v['n']} | "
                            + " | ".join(
                                fmt_ci(v["methods"][m]["ci"]["abs_rel"], 4)
                                for m in methods
                            )
                            + " |"
                        )
                    L.append("")
                L += [
                    "By GT distance, AbsRel [CI95]:",
                    "",
                    "| bin (m) | n | " + " | ".join(methods) + " |",
                    "|---|---|" + "---|" * len(methods),
                ]
                for k, v in c["per_bin"].items():
                    L.append(
                        f"| {k} | {v['n']} | "
                        + " | ".join(
                            fmt_ci(v["methods"][m]["ci"]["abs_rel"], 4) for m in methods
                        )
                        + " |"
                    )
                L += [
                    "",
                    "Paired differences (first minus second; negative = first better), [CI95]:",
                    "",
                    "| pair | dAbsRel | dRMSE (m) | dDelta<1.25 |",
                    "|---|---|---|---|",
                ]
                for k, v in c["paired"].items():
                    L.append(
                        f"| {k} | {fmt_ci(v['abs_rel'])} | {fmt_ci(v['rmse'], 3)} | {fmt_ci(v['d1'])} |"
                    )
                L.append("")
    L += [
        "## Coverage and fit notes",
        "",
        "```",
        json.dumps(res["coverage"], indent=1),
        "```",
        "",
    ]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-split", choices=["train", "val"], required=True)
    ap.add_argument(
        "--n-boot",
        type=int,
        default=0,
        help="debug override of the protocol resample count (train debug only)",
    )
    a = ap.parse_args()
    proto = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    cfg = load_config()
    if a.eval_split == "val":
        proto_commit = preflight_val(proto)
        assert not a.n_boot, "no --n-boot override on val"
    else:
        proto_commit = "debug-train-insample"
    nb, seed = (
        (a.n_boot or proto["bootstrap"]["n_resamples"]),
        proto["bootstrap"]["seed"],
    )
    t0 = time.time()
    for s in ("train", "val"):
        assert (
            sha256(PROJECT_DIR / proto["data"]["split_dir"] / f"{s}.txt")
            == proto["data"]["split_sha256"][s]
        ), f"{s}.txt changed"
    ids = {
        s: (PROJECT_DIR / proto["data"]["split_dir"] / f"{s}.txt").read_text().split()
        for s in ("train", "val")
    }
    df = load_objects(proto, cfg)
    cl = image_clusters(proto, ids, proto["bootstrap"]["hamming_max"])
    ft = df[["frame", "fy", "cy", "cx", "img_w", "img_h"]].drop_duplicates("frame")
    det = detection_table(cfg, ft)
    # ---- val labels stay untouched until the fit is done (train frames only below)
    tr = df[df.split == "train"].reset_index(drop=True)
    det_tr = det[det.frame.isin(set(ids["train"]))].reset_index(drop=True)
    fit = fit_all(proto, cfg, tr, det_tr, cl["train"])
    print("fit done", round(time.time() - t0, 1), "s", flush=True)

    # ---- evaluation population: DistFormer filter rows of the evaluated split
    ev = df[(df.split == a.eval_split) & df.distformer].reset_index(drop=True)
    clusters_all = ev.frame.map(cl[a.eval_split]).to_numpy()
    det_ev = det[det.frame.isin(set(ids[a.eval_split]))].reset_index(drop=True)
    methods = proto["methods"]["report_order"]
    pairs = [tuple(p) for p in proto["methods"]["paired"]]
    results, coverage = {}, dict(n_gt_objects=len(ev), n_dets_eval_frames=len(det_ev))
    box_gt = pd.DataFrame(dict(x1=ev.x1, y1=ev.y1, x2=ev.x2, y2=ev.y2, cls=ev.type))
    preds_gt = predict_methods(ev, box_gt, fit, cfg)
    results["gt"] = {
        g: evaluate(
            proto, ev, preds_gt, g, "gt", clusters_all, methods, nb, seed, pairs
        )
        for g in proto["gt_definitions"]
    }
    mt = match_dets(ev, det_ev, cfg["yolo"]["match_iou"])
    mk = mt.matched.to_numpy()
    coverage["yolo_matched"] = int(mk.sum())
    coverage["yolo_match_rate_by_class"] = {
        c: float(mt.matched[mt.type == c].mean()) for c in sorted(mt.type.unique())
    }
    evm = ev[mk].reset_index(drop=True)
    box_y = pd.DataFrame(
        dict(
            x1=mt.yx1[mk].to_numpy(),
            y1=mt.yy1[mk].to_numpy(),
            x2=mt.yx2[mk].to_numpy(),
            y2=mt.yy2[mk].to_numpy(),
            cls=mt.ycls[mk].to_numpy(),
        )
    )
    preds_y = predict_methods(evm, box_y, fit, cfg)
    results["yolo"] = {
        g: evaluate(
            proto, evm, preds_y, g, "yolo", clusters_all[mk], methods, nb, seed, pairs
        )
        for g in proto["gt_definitions"]
    }
    off_used = {}
    for ref in ("near", "lidar"):
        keys = B.camera_key(ev.fy, ev.cy)
        o = fit[ref]["offsets"]
        off_used[ref] = dict(
            n_cameras_fit=len(o),
            n_cameras_used=sum(v["used"] for v in o.values()),
            eval_objects_with_used_camera=float(
                np.mean([o.get(str(k), dict(used=False))["used"] for k in keys])
            ),
        )
    coverage["gp_offset_cameras"] = off_used
    coverage["disnet_clipped"] = dict(CLIPPED, floor_m=DISNET_MIN_Z_M)
    coverage["fit"] = {
        r: dict(
            H=fit[r]["H"],
            offsets=fit[r]["offsets"],
            cue_params={
                k: {kk: vv for kk, vv in v.items() if kk != "bins"}
                for k, v in fit[r]["cue_params"].items()
            },
            n_pop=fit[r]["n_pop"],
            n_cue_fit=fit[r]["n_cue_fit"],
            disnet=dict(
                log=fit[r]["disnet"]["log"],
                n_fit=fit[r]["disnet"]["n_fit"],
                n_holdout=fit[r]["disnet"]["n_holdout"],
                dims={c: list(v) for c, v in fit[r]["disnet"]["dims"].items()},
            ),
        )
        for r in ("near", "lidar")
    }
    meta = dict(
        eval_split=a.eval_split,
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        protocol_commit=proto_commit,
        head=git("rev-parse", "HEAD").strip(),
        protocol_sha256=sha256(PROTOCOL),
        n_boot=nb,
        seed=seed,
        wall_s=round(time.time() - t0, 1),
        code_sha256={k: sha256(PROJECT_DIR / k) for k in proto["code_sha256"]},
    )
    res = dict(meta=meta, results=results, coverage=coverage)
    run = out_dir(
        cfg, "v11_baselines" if a.eval_split == "val" else "v11_baselines_DEBUG_train"
    )
    (run / "results.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    (run / "results.md").write_text(render_md(res, proto), encoding="utf-8")
    print("written", run, flush=True)


if __name__ == "__main__":
    main()
