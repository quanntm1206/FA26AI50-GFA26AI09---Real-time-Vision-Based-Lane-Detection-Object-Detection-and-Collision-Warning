# KITTI tracking (OUT / TRK)

## Findings (yolov8s-seg + ByteTrack, all 21 KITTI train sequences)

Measured with the package evaluator (IoU 0.5, no official truncation/occlusion filter):

| Metric | Value |
|--------|-------|
| IDF1 | 0.382 |
| MOTA | 0.253 |
| FN / GT | 23400 / 38770 |
| FP | 4830 |
| ID switches | 727 |

The dominant loss is **missed detections**, not association.

### Bug: forcing `conf=0.25` on `model.track`

`export()` previously called `model.track(..., conf=0.25)`. Ultralytics `Model.track` sets
`conf=0.1` when `conf` is omitted (`ultralytics/engine/model.py`: trackers need low-confidence
input) because ByteTrack second-stage association uses detections between `track_low_thresh` 0.1
and `track_high_thresh` 0.25. With `conf=0.25` that stage receives nothing.

**Default behaviour change:** `conf=None` (CLI: omit `--conf`) means do **not** pass `conf` to
`model.track` (Ultralytics default 0.1). Recorded "effective" conf in `tracking_metrics.json` /
`run_manifest.json` is `0.1` when omitted.

### imgsz and parked rows

KITTI images are 1242x375. At `imgsz=640` cars in parked rows merge into one large box; many are
missed (cars >= 100 px tall: ~31 % missed at IoU 0.5; 50-100 px: ~63 %). Sweep higher `imgsz`.

### Own metrics vs KITTI-filtered

Our evaluator counted truncated / heavily occluded / < 25 px GT as misses. Official KITTI 2D-box
eval (TrackEval `kitti_2d_box.py`: max_occlusion 2, max_truncation 0, min_height 25; Van /
Person_sitting and truncated/occluded GT are distractors; unmatched preds with height <= 25 px
removed) does not. `kitti-eval` now writes both `metrics` / `metrics_detail` (unchanged semantics)
and `metrics_kitti_filtered` (+ per class). Evaluator version `v2`.

`imgsz`, effective `conf`, and `tracker` are recorded in `tracking_metrics.json` and runtime
`run_manifest.json` — **not** in each `track_frame_v1` `model` block (contract frozen).

## Dev / held-out rule

| Split | Sequences | Use |
|-------|-----------|-----|
| **dev** | 0000-0010 | Tune / sweep here |
| **heldout** | 0011-0020 | Final chosen config only (`--confirm-heldout` required) |

Never peek at held-out while choosing hyperparameters.

## How to run the sweep

From the machine venv, with `machine/` on `PYTHONPATH` (or `cd` there):

```bash
python tracking_sweep.py   --result /path/to/result_yolov8s-seg_seed17.json   --kitti /path/to/KITTI/Tracking   --out-dir /path/to/tracking_sweep_dev   --split dev   --imgsz 640 960 1280   --conf 0.25 none   --tracker bytetrack botsort   --device 0
```

Each combo lands in
`<out-dir>/<model>_<tracker>_img<imgsz>_conf<c>/` (resume: skip if `tracking_metrics.json`
exists; never overwrite). Summary: `sweep_dev.json` + `sweep_dev.md` (IDF1/MOTA/FN/FP/IDSW for
own and kitti_filtered, plus mean detector+tracker ms/frame).

Held-out after freezing a config:

```bash
python tracking_sweep.py ... --split heldout --confirm-heldout --imgsz <chosen> --conf <chosen> --tracker <chosen>
```

## Freezing the chosen config

1. Pick the best row on **dev** (prefer `metrics_kitti_filtered` IDF1/MOTA, check FN and latency).
2. Record `model`, `tracker`, `imgsz`, `conf` (or `none`) in this file under **Result**.
3. Re-run that single combo on **heldout** with `--confirm-heldout`.
4. Ship those flags to `export` / `kitti-eval` / `perception_runtime` / `parallel_perception`.

## Result (filled after sweep)

_Placeholder — Claude fills after the sweep runs on real KITTI data._
