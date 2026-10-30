"""DisNet (B2) refitted against each reference (near, centre) for the Val selection table.

Same recipe as scripts/03_run_distance.py (6 features, GT class, weighted MSE, 3 seeds, holdout early stopping), but the target
distance is the chosen reference. Writes one CSV row per (Val object, reference, box type) with the 3 seed predictions;
scripts/12_select_on_val.py merges it on (frame, obj_idx).

  /d/adas_work/.venv/Scripts/python.exe scripts/12b_disnet_reference.py
The Test day is dropped right after loading and never used."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import REF_COL, REFS, assert_no_test_day, fit_set, for_ref, load_audit_objects, load_script, val_with_yolo
from dtt.config import load_config, out_dir, write_json
from dtt.disnet import class_mean_dims, make_features, predict, sample_weights, train_disnet


def main():
    cfg = load_config()
    kept, frames, info = load_audit_objects(cfg)
    assert_no_test_day(kept, cfg)
    print("Test rows dropped:", info, flush=True)
    classes, edges = cfg["filter"]["classes"], cfg["distance_bins_m"]
    fit = fit_set(kept)
    hold = kept[(kept.split == "train") & kept.holdout]
    val = val_with_yolo(cfg, load_script("03_run_distance.py"), kept, frames)
    assert_no_test_day(val, cfg)
    dims = class_mean_dims(fit, classes)
    feats = lambda o, box, cls: make_features(box[0], box[1], box[2], box[3], o.img_w, o.img_h, cls, dims)
    gt_box = lambda o: o[["x1", "y1", "x2", "y2"]].to_numpy().T
    run = out_dir(cfg, "disnet_reference")
    rows, log = [], {}
    for ref in REFS:
        f, h, col = for_ref(fit, ref), for_ref(hold, ref), REF_COL[ref]
        w, _ = sample_weights(f.type.to_numpy(), f[col].to_numpy(), edges)
        out_gt = pd.DataFrame(dict(frame=val.frame, obj_idx=val.idx, ref=ref, boxes="gt"))
        m = val.matched.to_numpy()
        out_yolo = pd.DataFrame(dict(frame=val.frame[m], obj_idx=val.idx[m], ref=ref, boxes="yolo"))
        for seed in cfg["seeds_disnet"]:
            model, norm, hist = train_disnet(feats(f, gt_box(f), f.type), f[col].to_numpy(), w, feats(h, gt_box(h), h.type), h[col].to_numpy(), cfg, seed)
            print(f"{ref} seed {seed}: {len(hist)} epochs, best holdout AbsRel {min(hist):.4f}", flush=True)
            log[f"{ref}_{seed}"] = dict(epochs=len(hist), best_holdout_abs_rel=min(hist))
            out_gt[f"pred_seed{seed}"] = predict(model, norm, feats(val, gt_box(val), val.type))
            vy = val[m]
            out_yolo[f"pred_seed{seed}"] = predict(model, norm, feats(vy, vy[["yx1", "yy1", "yx2", "yy2"]].to_numpy().T, vy.type))   # GT class, as B2
        rows += [out_gt, out_yolo]
    pd.concat(rows, ignore_index=True).to_csv(run / "disnet_val_predictions.csv", index=False)
    write_json(run / "disnet_reference.json", dict(test_drop=info, training=log, class_mean_dims={c: list(v) for c, v in dims.items()},
                                                   n_fit=len(fit), n_holdout=len(hold), n_val=len(val),
                                                   note="target = the reference distance; features and recipe as scripts/03 (B2)."), cfg, n_samples=len(fit))
    print("written to", run)


if __name__ == "__main__":
    main()
