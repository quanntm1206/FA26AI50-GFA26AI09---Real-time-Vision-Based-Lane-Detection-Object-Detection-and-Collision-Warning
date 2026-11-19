#!/bin/bash
# Fold A test of the friend's 6 fold-B-trained D4 runs (+ D1 on fold A), same settings as the fold-B final scoring.
set -u
PY=~/adas_object_work/.venv/bin/python
PKG="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"
A=/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004
R=$A/eval_review_v1; H=$A/d4/human_pack_v1
RUNS=/mnt/d/FA26AI71_d4/runs_foldB_friend
W=/mnt/d/FA26AI71_d4/eval_d4_foldA
SRC="/mnt/c/Users/Admin/Downloads/d4_foldB_m2_friend_unpushed_20261023/out/results"
REV=("$R/exports/a73_eval_review_p01_partial51.json" $R/exports/drive_20261020/a73_eval_review_p*.json)
mkdir -p $RUNS $W
for j in d4_foldB_s17_maskon d4_foldB_s17_maskoff d4_foldB_s29_maskon d4_foldB_s29_maskoff d4_foldB_s43_maskon d4_foldB_s43_maskoff; do
  mkdir -p $RUNS/$j/weights
  [ -f $RUNS/$j/weights/best.pt ] || cp "$SRC/$j/weights/best.pt" $RUNS/$j/weights/
  [ -s $RUNS/$j/result.json ] || git -C /mnt/e/wt_d4 show "origin/object/d420261022-m2-friend-foldB:results/d4_20261022_m2_friend_foldB/jobs/$j/result.json" > $RUNS/$j/result.json
done
sha256sum $RUNS/*/weights/best.pt | cut -c1-12
cd "$PKG/machine/exp"
COMMON=(--a-root $A --objects $A/objects_v2/object_frames.jsonl --union $R/eval_union.jsonl --reviews "${REV[@]}" --human-frames $H/frames.json --work $W)
$PY d4_eval.py frames "${COMMON[@]}" && \
$PY d4_eval.py predict "${COMMON[@]}" --runs $RUNS --baselines d1_rfs=$HOME/adas_object_work/results_finetune/result_yolov8s_ft960rfs_seed17.json && \
$PY d4_eval.py score "${COMMON[@]}" --min-conf 0.25 --remap off on rider-only --auto-mislocalized 0.1 && \
$PY d4_eval.py unjudged-page "${COMMON[@]}" --fold A --min-conf 0.25 --auto-mislocalized 0.1
echo "== foldA exit $?"
ls $W/pages
