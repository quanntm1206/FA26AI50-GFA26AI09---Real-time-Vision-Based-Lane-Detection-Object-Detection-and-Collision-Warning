"""v8 step 5: run the body-type classifier on KITTI Object crops (no Test day) and check it on dashcam images.

  /d/adas_work/.venv/Scripts/python.exe scripts/72_vtype_kitti.py [--run <vtype run folder>]

1) Predicts every non-test Car/Van/Truck object twice: GT-box crop and matched-YOLO-box crop (pad v8.crop_pad), softmax with
   the run's temperature -> outputs/<utc>_vtype_kitti/preds.csv (read by 73_distance_vtype.py).
2) Dashcam check (descriptive, protocol_v8_vtype.json "dashcam_check"), Train-D1 holdout and Val, GT boxes:
   predicted-type distribution, mean / sd of the true height dim_h per predicted type, relative height error
   |H_web[type] - dim_h| / dim_h vs the generic median height, per confidence threshold tau (rejected -> generic),
   and the old CompCars classifier (yolo11s-cls-car) mapped to the same heights as a baseline.
3) A crop grid per predicted type (Val) for a visual check.
Default run = deployed_run of the latest vtype_summary."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import load_audit_objects, load_script, match_yolo
from dtt.config import (
    PROJECT_DIR,
    latest_run,
    load_config,
    out_dir,
    path_of,
    root,
    write_json,
)
from dtt.vtype.model import build, preprocess_crops, softmax

OLD_CLS = "07_KHANG_PIPELINE_HANDOFF/models/yolo11s-cls-car_best.pt"
OLD_MAP = {
    "low": "Seden",
    "tall": "SUV",
    "pickup": "Pickup",
}  # minibus_van -> no height (generic), like "Other"
BATCH = 256
GRID_N = 24


def crop(img, x1, y1, x2, y2, pad):
    H, W = img.shape[:2]
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    a, b = int(max(0, x1 - pw)), int(max(0, y1 - ph))
    c, d = int(min(W, x2 + pw + 1)), int(min(H, y2 + ph + 1))
    if c - a < 2 or d - b < 2:
        return None
    return img[b:d, a:c]


def load_classifier(cfg, run_dir):
    r = json.loads((run_dir / "run.json").read_text())
    m = build(r["backbone"], len(r["classes"]), pretrained=False)
    m.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    return m.eval(), r


@torch.no_grad()
def predict(model, crops, size, dev, temp):
    out = np.full((len(crops), model.num_classes), np.nan, np.float32)
    ok = [i for i, c in enumerate(crops) if c is not None]
    for s in range(0, len(ok), BATCH):
        idx = ok[s : s + BATCH]
        x = torch.from_numpy(preprocess_crops([crops[i] for i in idx], size)).to(dev)
        out[idx] = softmax(model(x).float().cpu().numpy() / temp)
    return out


def old_predict(crops):
    from ultralytics import YOLO

    m = YOLO(str(root() / OLD_CLS))
    names, top = m.names, []
    for s in range(0, len(crops), BATCH):
        part = [
            c[:, :, ::-1] if c is not None else np.zeros((8, 8, 3), np.uint8)
            for c in crops[s : s + BATCH]
        ]  # BGR for ultralytics
        for r in m.predict(part, imgsz=224, verbose=False):
            top.append((names[int(r.probs.top1)], float(r.probs.top1conf)))
    return top


def height_check(df, heights, generic, taus, classes, reject):
    """Relative height error of the per-type height vs the generic one; rows = GT-box predictions of one subset."""
    out = {
        "n": int(len(df)),
        "generic_rel_err": float(
            (np.abs(generic[df.type].to_numpy() - df.dim_h) / df.dim_h).mean()
        ),
    }
    out["by_pred_type"] = {
        c: dict(
            n=int((df.pred == c).sum()),
            dim_h_mean=float(df.dim_h[df.pred == c].mean())
            if (df.pred == c).any()
            else None,
            dim_h_sd=float(df.dim_h[df.pred == c].std())
            if (df.pred == c).sum() > 1
            else None,
        )
        for c in classes
    }
    # share of dim_h variance explained by the predicted type (Car only): 1.0 = types separate heights perfectly
    car = df[df.type == "Car"]
    if len(car) > 2:
        gm = car.dim_h.mean()
        between = sum(
            ((car.pred == c).sum() * (car.dim_h[car.pred == c].mean() - gm) ** 2)
            for c in classes
            if (car.pred == c).any()
        )
        out["car_eta2_pred_type"] = float(between / ((car.dim_h - gm) ** 2).sum())
    out["tau"] = {}
    for tau in taus:
        use = (~df.pred.isin(reject)) & (df.conf >= tau) & df.size_ok
        H = np.where(
            use, df.pred.map(heights).astype(float), generic[df.type].to_numpy()
        )
        out["tau"][str(tau)] = dict(
            coverage=float(use.mean()),
            rel_err=float((np.abs(H - df.dim_h) / df.dim_h).mean()),
            rel_err_used=float((np.abs(H - df.dim_h) / df.dim_h)[use].mean())
            if use.any()
            else None,
            generic_err_used=float(
                (np.abs(generic[df.type].to_numpy() - df.dim_h) / df.dim_h)[use].mean()
            )
            if use.any()
            else None,
        )
    return out


def grid(df, imgs_dir, pad, classes, path, seed=17):
    tiles = []
    rng = np.random.default_rng(seed)
    for c in classes:
        sub = df[df.pred == c]
        pick = (
            sub.iloc[rng.choice(len(sub), min(GRID_N, len(sub)), replace=False)]
            if len(sub)
            else sub
        )
        row = []
        for r in pick.itertuples():
            im = cv2.imread(str(imgs_dir / f"{r.frame}.png"))
            cc = crop(im, r.x1, r.y1, r.x2, r.y2, pad)
            t = (
                cv2.resize(cc, (96, 96))
                if cc is not None
                else np.zeros((96, 96, 3), np.uint8)
            )
            cv2.putText(
                t,
                f"{r.dim_h:.2f}",
                (2, 92),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1,
            )
            row.append(t)
        row += [np.zeros((96, 96, 3), np.uint8)] * (GRID_N - len(row))
        lab = np.zeros((96, 120, 3), np.uint8)
        cv2.putText(
            lab,
            f"{c} n={len(sub)}",
            (2, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )
        tiles.append(np.hstack([lab] + row))
    cv2.imwrite(str(path), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--no-old", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    v8 = cfg["v8"]
    if args.run:
        run_dir = PROJECT_DIR / "outputs" / args.run
    else:
        summ = json.loads(
            (latest_run(cfg, "vtype_summary") / "vtype_summary.json").read_text()
        )
        run_dir = PROJECT_DIR / "outputs" / summ["deployed_run"]
    model, rj = load_classifier(cfg, run_dir)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    classes = rj["classes"]
    heights = json.loads((PROJECT_DIR / v8["heights_path"]).read_text())["heights_m"]
    kept, frames, _ = load_audit_objects(cfg)
    assert not (kept.split == "test").any()
    mod03 = load_script("03_run_distance.py")
    ev = match_yolo(
        cfg, mod03, kept, frames
    )  # YOLO box matched to every non-test object
    ev = ev[ev.type.isin(v8["apply_to_kitti_types"])].reset_index(drop=True)
    imgs = path_of(cfg, "kitti_object") / "image_2"
    gt_crops, y_crops = [], []
    for f, g in ev.groupby("frame", sort=False):
        im = cv2.imread(str(imgs / f"{f}.png"))[:, :, ::-1]
        for r in g.itertuples():
            gt_crops.append((r.Index, crop(im, r.x1, r.y1, r.x2, r.y2, v8["crop_pad"])))
            y_crops.append(
                (
                    r.Index,
                    crop(im, r.yx1, r.yy1, r.yx2, r.yy2, v8["crop_pad"])
                    if r.matched
                    else None,
                )
            )
    order = [i for i, _ in gt_crops]
    p_gt = predict(
        model, [c for _, c in gt_crops], v8["img_size"], dev, rj["temperature"]
    )
    p_y = predict(
        model, [c for _, c in y_crops], v8["img_size"], dev, rj["temperature"]
    )
    P = pd.DataFrame(index=order)
    for name, p in (("gt", p_gt), ("y", p_y)):
        for j, c in enumerate(classes):
            P[f"p{name}_{c}"] = p[:, j]
    ev = ev.join(P)
    for name in ("gt", "y"):
        pr = ev[[f"p{name}_{c}" for c in classes]].to_numpy()
        ok = ~np.isnan(pr).any(1)
        ev[f"pred_{name}"] = np.where(
            ok, np.array(classes)[np.nan_to_num(pr).argmax(1)], None
        )
        ev[f"conf_{name}"] = np.where(ok, np.nan_to_num(pr).max(1), np.nan)
    if not args.no_old:
        top = old_predict([dict(gt_crops)[i] for i in ev.index])
        ev["old_cls"], ev["old_conf"] = [t[0] for t in top], [t[1] for t in top]
    run = out_dir(cfg, "vtype_kitti")
    keep_cols = (
        [
            "frame",
            "idx",
            "type",
            "split",
            "holdout",
            "day",
            "x1",
            "y1",
            "x2",
            "y2",
            "box_h",
            "dim_h",
            "Z",
            "z_near",
            "near_ok",
            "matched",
            "yiou",
            "yx1",
            "yy1",
            "yx2",
            "yy2",
            "ybox_h",
            "ycls",
            "pred_gt",
            "conf_gt",
            "pred_y",
            "conf_y",
        ]
        + [c for c in ev.columns if c.startswith(("pgt_", "py_"))]
        + (["old_cls", "old_conf"] if not args.no_old else [])
    )
    ev[keep_cols].to_csv(run / "preds.csv", index=False)
    fit = ev[(ev.split == "train") & ~ev.holdout]
    generic = fit.groupby("type").dim_h.median()
    res = dict(
        classifier_run=run_dir.name,
        backbone=rj["backbone"],
        temperature=rj["temperature"],
        heights_m=heights,
        generic_dim_h_median_fit=generic.to_dict(),
        n_objects=int(len(ev)),
        n_matched_yolo=int(ev.matched.sum()),
    )
    for sub, m in (
        ("holdout_D1", (ev.split == "train") & ev.holdout),
        ("val", ev.split == "val"),
    ):
        d = ev[m].assign(
            pred=ev.pred_gt[m],
            conf=ev.conf_gt[m],
            size_ok=ev.box_h[m] >= v8["min_box_px"],
        )
        res[sub] = dict(
            new=height_check(
                d, heights, generic, v8["tau_grid"], classes, v8["reject_classes"]
            ),
            pred_dist_by_kitti_type={
                t: d[d.type == t].pred.value_counts().to_dict()
                for t in v8["apply_to_kitti_types"]
            },
        )
        if not args.no_old:
            do = d.assign(pred=d.old_cls.map(OLD_MAP).fillna("Other"), conf=d.old_conf)
            res[sub]["old_compcars"] = height_check(
                do, heights, generic, [0.0], classes, ["Other"]
            )
        # agreement GT-box vs YOLO-box prediction (same object)
        mm = m & ev.matched & ev.pred_y.notna()
        res[sub]["gt_vs_yolo_crop_agreement"] = float(
            (ev.pred_gt[mm] == ev.pred_y[mm]).mean()
        )
    grid(
        ev[ev.split == "val"].assign(pred=ev.pred_gt),
        imgs,
        v8["crop_pad"],
        classes,
        run / "grid_val_by_pred.jpg",
    )
    write_json(run / "vtype_kitti.json", res, cfg)
    for sub in ("holdout_D1", "val"):
        r = res[sub]["new"]
        print(
            sub,
            "generic err",
            round(r["generic_rel_err"], 4),
            "eta2",
            round(r.get("car_eta2_pred_type", float("nan")), 3),
            {
                t: (round(v["coverage"], 2), round(v["rel_err"], 4))
                for t, v in r["tau"].items()
            },
        )
        print(
            "   by pred",
            {
                c: (v["n"], v["dim_h_mean"] and round(v["dim_h_mean"], 3))
                for c, v in r["by_pred_type"].items()
            },
        )
        if "old_compcars" in res[sub]:
            o = res[sub]["old_compcars"]
            print(
                "   old",
                round(o["tau"]["0.0"]["rel_err"], 4),
                "eta2",
                round(o.get("car_eta2_pred_type", float("nan")), 3),
                {
                    c: (v["n"], v["dim_h_mean"] and round(v["dim_h_mean"], 3))
                    for c, v in o["by_pred_type"].items()
                },
            )
        print("   gt/yolo agreement", round(res[sub]["gt_vs_yolo_crop_agreement"], 3))
    print("wrote", run)


if __name__ == "__main__":
    main()
