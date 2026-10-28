# D4-7c pre-registration (written 2026-10-27, BEFORE any D4-7c training)

## Background (post-hoc, already seen)
On 2026-10-27, after all 9/10-class results were known, the team decided the collision-warning detector only needs the
7 collision classes (pedestrian, rider, car, truck, bus, motorcycle, bicycle; traffic light / traffic sign / train
dropped). The post-hoc 7-class re-analysis (`docs/reports/review2/charts/seven_class.json`) showed D4 mask-on as the
best family, but fold A was not robust (session bootstrap and GT1 CIs include 0). This file fixes the rule for a NEW
experiment so its result is not post-hoc.

## Experiment
- Runs `d4_7c_fold{A,B}_s{17,29,43}_maskon` (`Phân chia/Integration_Triet_Khang/docker/d4-train/jobs_7c.json`):
  exactly the D4 mask-on recipe (parent D1 seed 17 `d1_rfs_best.pt` sha256 f5d7772f…, epochs 12, lr0 0.002,
  imgsz 960, batch 16, patience 5, SGD, deterministic, h_repeat 10, s_repeat 2, ignore_mask true) plus
  `classes = [0,1,2,3,4,6,7]` (Ultralytics label filter for train and val; the 10-class head and class order are unchanged).
- Same D4 pack as the 10-class D4 runs (`dataset_pack_sha256` bc909ee2…). A run with another pack sha is excluded.
- Machines: this PC fold A s17/s29, friend fold B s17/s29, laptop RTX 4060 fold A s43 + fold B s43. Batch may drop to 8
  only on CUDA OOM (recorded in `overrides`; Ultralytics nbs = 64 keeps the effective batch).

## Evaluation (fixed now)
- A73 AP over the 7 classes (`ap7` in `charts/seven_class.py`): predictions @960 FP16, conf ≥ 0.25, IoU 0.5,
  remap on, merged ground truth GT3 (`eval_all_{A,B}` truth: same review files and unjudged merges). D4-7c boxes not in
  GT3 are reviewed blind (same page tool) before the decision; unreviewed boxes are excluded and their count reported.
- Paired session-cluster bootstrap, 2000 draws, seed 17 (`cluster_boot.cluster_of`), mean over 3 seeds per side.

## Decision rule
- **Primary (accept D4-7c)**: AP7(D4-7c, 3 seeds) − AP7(D1, seeds 17/29/43) has CI95 > 0 in BOTH test folds,
  AND BDD val mAP50-95 over the 7 classes of every D4-7c run ≥ D1 seed 17 BDD7 − 0.005 (0.3797 − 0.005 = 0.3747).
- **Secondary (reported, not decisive)**: AP7(D4-7c) − AP7(D4 10-class mask-on, same fold and seeds); D4-7c − Control.
- If the primary rule fails, runtime keeps D1 + remap with the 7-class runtime filter.

## Addendum 2026-10-28 (before any m3 result exists)
- m3_laptop (RTX 4060 Laptop, 8 GB) runs both of its jobs (`d4_7c_fold{A,B}_s43_maskon`) with batch 8 from the start,
  approved by Quân after a batch-8 measurement on that machine. Ultralytics nbs = 64 keeps the optimizer step at 64
  images (accumulate 8 instead of 4) and scales weight decay the same way; only BatchNorm statistics use 8 images.
  Recorded via `args.yaml` (`batch: 8`) and the m3 report. The rule above is unchanged; seed 43 is reported with this
  note, and a sensitivity check without seed 43 is reported next to the 3-seed result.

## Addendum 2 2026-10-28 (before any seed-43 result exists)
- Superseding addendum 1: the two seed-43 jobs (`d4_7c_fold{A,B}_s43_maskon`) run on this PC (RTX 5060 Ti 16 GB, same
  machine as fold A s17/s29) instead of the laptop, with the recipe batch 16 (no batch change). The only change is the
  data-loader `workers` (allowed by AGENTS.md), chosen by a short speed/RAM measurement and recorded in `args.yaml`.
  Pack: `/mnt/f/d4/d4_pack_v1` (index sha bc909ee2, both folds). The laptop does not run D4-7c.
