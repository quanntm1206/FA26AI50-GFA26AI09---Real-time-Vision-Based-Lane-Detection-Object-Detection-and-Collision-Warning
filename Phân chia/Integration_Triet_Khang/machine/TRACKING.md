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
`<out-dir>/<split>/<model>_<tracker>_img<imgsz>_conf<c>/` (resume: skip if `tracking_metrics.json`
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

## Result (tracking_protocol_v2)

Chosen config (protocol v2): **yolov8s detect**, **imgsz 960**, **conf 0.25**, **BoT-SORT** (ultralytics botsort.yaml frozen; sha in protocol).
Masks still come from **yolov8s-seg** predict + IoU association (see protocol masks).

### Selection split (0000-0010) - tune only

| Config | IDF1 | MOTA | ID switches |
|--------|------|------|-------------|
| yolov8s-seg bytetrack 640 conf0.25 | 0.446 | 0.259 | - |
| yolov8s bytetrack 640 conf0.25 | 0.813 | 0.708 | 173 |
| yolov8s botsort 960 conf0.25 **(chosen)** | 0.8726 | 0.8043 | 77 |

### Report split (0011-0020) - TRK-01 numbers

| Config | IDF1 | MOTA | ID switches | Car IDF1/MOTA | Pedestrian IDF1/MOTA |
|--------|------|------|-------------|---------------|----------------------|
| yolov8s bytetrack 640 conf0.25 (baseline) | 0.7068 | 0.5976 | 291 | 0.8258 / 0.7407 | 0.5896 / 0.4662 |
| yolov8s botsort 960 conf0.25 **(chosen)** | 0.7117 | 0.6419 | 228 | 0.8128 / 0.7793 | 0.6165 / 0.5158 |

Primary metric for reporting: metrics_kitti_filtered (TrackEval-style filters). Class-balance limit: Pedestrian GT 479 (selection) vs 10591 (report) - do not compare Pedestrian across splits.

### Previous official TRK-01 (superseded)

yolov8s-seg + ByteTrack 640, all 21 sequences, own metric v1: IDF1 0.3819, MOTA 0.2531, ID switches 727.

### Reproduce

```bash
# report_split once (machine_3 runner writes tracking_v2_<machine>)
python track_tools.py kitti-eval \
  --result results_machine_3_heavy/result_yolov8s_seed17.json \
  --kitti /path/to/KITTI/Tracking \
  --out /path/to/tracking_v2_machine_3_heavy \
  --sequences 0011 0012 0013 0014 0015 0016 0017 0018 0019 0020
# defaults: imgsz 960, conf 0.25, tracker botsort (from protocol/tracking_protocol_v2.json)
```

