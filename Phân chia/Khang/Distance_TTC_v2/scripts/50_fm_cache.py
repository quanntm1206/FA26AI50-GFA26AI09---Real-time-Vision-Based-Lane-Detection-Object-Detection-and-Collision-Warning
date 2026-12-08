"""v6 step 3: depth-model statistics for every non-Test frame (KITTI Object days D1, D2, D4).

  /d/adas_work/.venv/Scripts/python.exe scripts/50_fm_cache.py [--max-frames N]

For each frame: every cached YOLO detection and every filtered GT object get the depth percentiles of the ROIs in config
v6.fm_rois / v6.fm_percentiles. Writes outputs/<utc>_fm_cache/{det_fm.csv, gt_fm.csv, fm_cache.json}.
The Test day is dropped by load_audit_objects and asserted absent; Test frames are only processed by 56_test3_confirm.py."""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import assert_no_test_day, load_audit_objects
from dtt.config import load_config, out_dir, path_of, write_json
from dtt.fm_depth import DepthModel, roi_columns, roi_stats
from dtt.split import load_split
from dtt.config import latest_run
from dtt.v6 import detections


def run_frames(cfg, model, frames, det, kept, log_every=500):
    v6 = cfg["v6"]
    cols = roi_columns(v6["fm_rois"], v6["fm_percentiles"])
    base = path_of(cfg, "kitti_object") / "image_2"
    det_by, gt_by = (
        {f: g for f, g in det.groupby("frame")},
        {f: g for f, g in kept.groupby("frame")},
    )
    det_rows, gt_rows, ms = [], [], []
    for k in range(0, len(frames), v6["fm_batch"]):
        batch = frames[k : k + v6["fm_batch"]]
        ims = [
            cv2.cvtColor(cv2.imread(str(base / f"{f}.png")), cv2.COLOR_BGR2RGB)
            for f in batch
        ]
        t = time.perf_counter()
        depths = model.predict(ims)
        ms.append((time.perf_counter() - t) * 1000 / len(batch))
        for f, d in zip(batch, depths):
            if f in det_by:
                g = det_by[f]
                det_rows.append(
                    pd.DataFrame(
                        roi_stats(
                            d,
                            g[["x1", "y1", "x2", "y2"]].to_numpy(),
                            v6["fm_rois"],
                            v6["fm_percentiles"],
                        ),
                        columns=cols,
                    ).assign(frame=f, det_idx=g.det_idx.to_numpy())
                )
            if f in gt_by:
                g = gt_by[f]
                gt_rows.append(
                    pd.DataFrame(
                        roi_stats(
                            d,
                            g[["x1", "y1", "x2", "y2"]].to_numpy(),
                            v6["fm_rois"],
                            v6["fm_percentiles"],
                        ),
                        columns=cols,
                    ).assign(frame=f, idx=g.idx.to_numpy())
                )
        if (k // v6["fm_batch"]) % max(1, log_every // v6["fm_batch"]) == 0:
            print(
                f"{k + len(batch)}/{len(frames)} frames, {np.mean(ms):.1f} ms/img",
                flush=True,
            )
    det_fm = (
        pd.concat(det_rows, ignore_index=True)
        if det_rows
        else pd.DataFrame(columns=cols + ["frame", "det_idx"])
    )
    gt_fm = (
        pd.concat(gt_rows, ignore_index=True)
        if gt_rows
        else pd.DataFrame(columns=cols + ["frame", "idx"])
    )
    return det_fm, gt_fm, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--max-frames", type=int, default=None, help="smoke test on the first N frames"
    )
    args = ap.parse_args()
    cfg = load_config()
    kept, frames, info = load_audit_objects(cfg)
    assert_no_test_day(kept, cfg)
    split = load_split(latest_run(cfg, "split") / "split.json")
    assert not any(split[f]["split"] == "test" for f in frames), (
        "Test frame in the frame list"
    )
    frames = frames[: args.max_frames] if args.max_frames else frames
    det = detections(cfg, frames)
    model = DepthModel(cfg)
    det_fm, gt_fm, ms = run_frames(
        cfg, model, frames, det, kept[kept.frame.isin(frames)]
    )
    run = out_dir(cfg, "fm_cache")
    det_fm.to_csv(run / "det_fm.csv", index=False, float_format="%.4f")
    gt_fm.to_csv(run / "gt_fm.csv", index=False, float_format="%.4f")
    write_json(
        run / "fm_cache.json",
        dict(
            test_drop=info,
            n_frames=len(frames),
            n_det=len(det_fm),
            n_gt=len(gt_fm),
            model=model.name,
            weights_sha256=model.weights_sha256(),
            n_params=model.n_params(),
            device=model.device,
            ms_per_image=dict(
                mean=float(np.mean(ms[1:] or ms)),
                p95=float(np.percentile(ms[1:] or ms, 95)),
                batch=cfg["v6"]["fm_batch"],
            ),
            rois=cfg["v6"]["fm_rois"],
            percentiles=cfg["v6"]["fm_percentiles"],
            smoke=bool(args.max_frames),
        ),
        cfg,
    )
    print(f"wrote {run}: {len(det_fm)} detections, {len(gt_fm)} GT objects")


if __name__ == "__main__":
    main()
