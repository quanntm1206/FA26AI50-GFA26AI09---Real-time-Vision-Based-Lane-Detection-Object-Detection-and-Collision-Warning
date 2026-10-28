#!/bin/bash
# W1 / D5 step 4: re-score every model of the GT3c table on GT4 (= GT3c + D5 agent verdicts) and GT4s (sure-only variant),
# same settings as rescore_gt3c.sh (min-conf 0.25, remap off/on, auto-mislocalized 0.1). Preds reused from eval_gt3c_<fold>.
# Work: eval_<gt>_<fold>. Build GT first: python merge_gt4.py --out $D/d5/gt4 ; --out $D/d5/gt4s --sure-only
#   bash rescore_gt4.sh gt4|gt4s
set -eu
GT=${1:?gt4|gt4s}
PY=~/adas_object_work/.venv/bin/python
PKG="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"; cd "$PKG/machine/exp"
A=/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004; R=$A/eval_review_v1; H=$A/d4/human_pack_v1; D=/mnt/d/FA26AI71_d4
REV=("$R/exports/a73_eval_review_p01_partial51.json" $R/exports/drive_20261020/a73_eval_review_p*.json)
COMMON=(--a-root $A --objects $A/objects_v2/object_frames.jsonl --union $R/eval_union.jsonl --reviews "${REV[@]}" --human-frames $H/frames.json)
for f in A B; do
  W=$D/eval_${GT}_$f; mkdir -p $W/preds; cp -f $D/eval_taskC/frames_test_*.txt $W/
  cp -f $D/eval_gt3c_$f/preds/*.jsonl $W/preds/
  ls $W/preds/*.jsonl | wc -l
  $PY d4_eval.py score "${COMMON[@]}" --work $W --unjudged-union $D/d5/$GT/$f/union.jsonl \
    --unjudged-reviews $D/d5/$GT/$f/review.json --min-conf 0.25 --remap off on --auto-mislocalized 0.1 | tail -n 1
done
