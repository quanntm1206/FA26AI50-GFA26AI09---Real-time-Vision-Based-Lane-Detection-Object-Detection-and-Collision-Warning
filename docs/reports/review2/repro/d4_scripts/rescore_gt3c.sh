#!/bin/bash
# Re-score every model of the D4-7c decision on GT3c (GT3 + 2026-10-28 D4-7c blind review), same settings as eval_all.
# Models: D4-7c x3, D1 s17/s29/s43, D4 10-class mask-on x3, Control x3 (+ mask-off for completeness). Work: eval_gt3c_<fold>.
set -eu
PY=~/adas_object_work/.venv/bin/python
PKG="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"; cd "$PKG/machine/exp"
A=/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004; R=$A/eval_review_v1; H=$A/d4/human_pack_v1; D=/mnt/d/FA26AI71_d4
REV=("$R/exports/a73_eval_review_p01_partial51.json" $R/exports/drive_20261020/a73_eval_review_p*.json)
COMMON=(--a-root $A --objects $A/objects_v2/object_frames.jsonl --union $R/eval_union.jsonl --reviews "${REV[@]}" --human-frames $H/frames.json)
mkdir -p $D/exports_7c; cp -f /mnt/c/Users/Admin/Downloads/a73_eval_review_puj7c_A.json /mnt/c/Users/Admin/Downloads/a73_eval_review_puj7c_B.json $D/exports_7c/
for f in A B; do
  [ $f = A ] && TR=B || TR=A
  python3 $D/taskC/merge_7c.py $f
  W=$D/eval_gt3c_$f; mkdir -p $W/preds; cp -f $D/eval_taskC/frames_test_*.txt $W/
  cp -f $D/eval_all_$f/preds/*.jsonl $W/preds/
  cp -f $D/eval_7c/preds/d47c_${TR}s*_test$f.jsonl $W/preds/
  ls $W/preds/*.jsonl | wc -l
  $PY d4_eval.py score "${COMMON[@]}" --work $W --unjudged-union $D/eval_7c_$f/merged_gt3c/union.jsonl \
    --unjudged-reviews $D/eval_7c_$f/merged_gt3c/review.json --min-conf 0.25 --remap off on --auto-mislocalized 0.1 | tail -n 1
done
