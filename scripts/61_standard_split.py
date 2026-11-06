"""v7: the standard KITTI 3D split (3DOP / Chen et al., 3,712 train / 3,768 val image lists from frustum-pointnets) for a
table comparable in protocol to Zhu & Fang (ICCV 2019) and DistFormer (CVIU 2025).

  /d/adas_work/.venv/Scripts/python.exe scripts/61_standard_split.py

Differences from those papers, stated in the output: frames of Test day D3 are removed from both lists (D3 stays out of
every fit); our object filter (KITTI moderate-like, 6 classes) instead of all objects; reference = nearest face of the 3D
box, not the 10th-percentile LiDAR point. Methods: B1, V2 (H_eff refitted on this train, centre), V2-M and FUc refitted
on this train (FUc cue parameters on YOLO-matched train objects; camera offsets from detections of each camera)."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import (
    add_cx,
    frame_clusters,
    load_audit_objects,
    load_script,
    ref_height,
)
from dtt.config import PROJECT_DIR, load_config, out_dir, write_json
from dtt.v6 import box_rows, cues, detections, fit_cues, match_dets, methods

GT_FM = DET_FM = None  # FUc needs no depth statistics: empty placeholders for box_rows
SPLIT_DIR = PROJECT_DIR / "protocols" / "kitti_3dop_split"


def main():
    cfg = load_config()
    std = load_script("60_v7_analysis.py").std_metrics
    lists = {
        s: set((SPLIT_DIR / f"{s}.txt").read_text().split()) for s in ("train", "val")
    }
    kept, frames, info = load_audit_objects(cfg)  # D3 dropped here
    add_cx(kept, cfg)
    kept = kept[kept.near_ok].reset_index(drop=True)
    det = detections(cfg, frames)
    det["fm_dummy"] = np.nan  # FUc does not use the depth model
    objs = match_dets(kept, det, cfg["yolo"]["match_iou"])
    global GT_FM, DET_FM
    DET_FM = det[["frame", "det_idx", "fm_dummy"]]
    GT_FM = objs[["frame", "idx"]].assign(fm_dummy=np.nan)
    classes = cfg["filter"]["classes"]
    tr, va = objs[objs.frame.isin(lists["train"])], objs[objs.frame.isin(lists["val"])]
    H_near = ref_height(tr, "near", classes)
    H_ctr = ref_height(tr, "center", classes)
    Q = dict(H=H_near, fm_col="fm_dummy", ss_min=10**9)
    tm = tr[tr.matched]
    P = fit_cues(
        cues(box_rows(tm, "yolo", GT_FM, DET_FM, ["fm_dummy"]), det, Q, cfg),
        tm.z_near.to_numpy(),
        cfg,
    )
    vm = va[va.matched].reset_index(drop=True)
    cl = vm.frame.map(frame_clusters(cfg, sorted(vm.frame.unique()))).to_numpy()
    res = dict(
        test_drop=info,
        n_train_frames=int(tr.frame.nunique()),
        n_val_frames=int(va.frame.nunique()),
        list_sizes={k: len(v) for k, v in lists.items()},
        n_val_matched=int(len(vm)),
        H_near=H_near,
        H_center=H_ctr,
        differences=[
            "D3 frames removed from both lists",
            "moderate-like filter, 6 classes",
            "nearest face of the 3D box as reference",
        ],
    )
    for boxes in ("gt", "yolo"):
        b = box_rows(vm, boxes, GT_FM, DET_FM, ["fm_dummy"])
        m = methods(cues(b, det, Q, cfg), P)
        h = (b.y2 - b.y1).to_numpy(float)
        preds = {
            "B1": b.fy.to_numpy(float)
            * np.array([cfg["prior_fixed_h"][c] for c in b.cls])
            / h,
            "V2-M": m["V2-M"],
            "FUc": m["FUc"],
        }
        res[boxes] = {
            "near": {
                k: std(p, vm.z_near.to_numpy(), cl, 2000, cfg["seed"])
                for k, p in preds.items()
            }
        }
        v2c = b.fy.to_numpy(float) * np.array([H_ctr[c] for c in b.cls]) / h
        res[boxes]["center_V2"] = std(v2c, vm.Z.to_numpy(), cl, 2000, cfg["seed"])
        cls = b.cls.to_numpy()
        res[boxes]["by_class_near"] = {
            k: {
                c: std(
                    p[cls == c],
                    vm.z_near.to_numpy()[cls == c],
                    cl[cls == c],
                    2000,
                    cfg["seed"],
                )
                for c in ("Car", "Pedestrian", "Cyclist")
                if (cls == c).sum() >= 20
            }
            for k, p in preds.items()
        }
        print(
            boxes,
            {k: round(v["abs_rel"]["est"], 4) for k, v in res[boxes]["near"].items()},
            "V2 centre",
            round(res[boxes]["center_V2"]["abs_rel"]["est"], 4),
            flush=True,
        )
    run = out_dir(cfg, "standard_split")
    write_json(run / "standard_split.json", res, cfg, n_samples=len(vm))
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
