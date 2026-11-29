#!/bin/bash
# W2 A73 evaluation (pre-registered: docs/reports/review2/w2_w3_preregistration.md). Same protocol as eval_7c.sh:
# a73_eval_predict FP16 conf 0.05 at the run's imgsz (R1 1280, R3/R2/R5 960); score conf >= 0.25, IoU 0.5,
# auto-mislocalized 0.1, remap off/on, truth GT4 (d5/gt4/<fold>) + agent verdicts of the new W2 boxes (d5/gt4w2/<fold>).
# Runs trained on fold A are tested on fold B and vice versa.
# Usage: eval_w2.sh predict | score <gt> [min_conf]      (re-run when more runs arrive; finished preds are skipped)
# <gt>: gt4w2, gt4w2s (d5/<gt>/<fold>) or gt3c (eval_7c_<fold>/merged_gt3c). min_conf other than 0.25 is sensitivity only.
set -eu
PY=~/adas_object_work/.venv/bin/python
PKG="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"; cd "$PKG/machine/exp"
A=/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004; R=$A/eval_review_v1; H=$A/d4/human_pack_v1; D=/mnt/d/FA26AI71_d4
REV=("$R/exports/a73_eval_review_p01_partial51.json" $R/exports/drive_20261020/a73_eval_review_p*.json)
COMMON=(--a-root $A --objects $A/objects_v2/object_frames.jsonl --union $R/eval_union.jsonl --reviews "${REV[@]}" --human-frames $H/frames.json)
W=$D/eval_w2
case "$1" in
  predict)
    mkdir -p $W/no_runs; cp -f $D/eval_taskC/frames_test_*.txt $W/
    for c in r1 r3 r2 r5; do
      BL=()
      for r in $D/runs_w2/w2_${c}_fold*_s*; do
        [ -f $r/result.json ] || continue
        n=$(basename $r); f=${n#w2_${c}_fold}; f=${f:0:1}; s=${n##*_s}
        BL+=(--baselines w2${c}_${f}s${s}=$r/result.json)
      done
      [ ${#BL[@]} -gt 0 ] || continue
      SZ=960; [ $c = r1 ] && SZ=1280
      echo "$c imgsz $SZ: ${BL[*]}"
      D4_EVAL_IMGSZ=$SZ $PY d4_eval.py predict "${COMMON[@]}" --work $W --runs $W/no_runs "${BL[@]}"
    done
    ls $W/preds ;;
  score)
    GT=${2:?gt4w2|gt4w2s|gt3c}; MC=${3:-0.25}
    for f in A B; do
      [ $f = A ] && TR=B || TR=A
      S=${W}_${GT}_$f; [ $MC = 0.25 ] || S=${W}_${GT}_c${MC#0.}_$f
      U=$D/d5/$GT/$f; [ $GT = gt3c ] && U=$D/eval_7c_$f/merged_gt3c
      mkdir -p $S/preds; cp -f $W/frames_test_*.txt $S/
      cp -f $W/preds/w2r?_${TR}s*_test$f.jsonl $S/preds/ 2>/dev/null || { echo "no runs for test fold $f"; continue; }
      cp -f $D/eval_gt3c_$f/preds/*.jsonl $S/preds/      # D1 x3, D4 x3, D4-7c x3, Control x3 on the same truth
      $PY d4_eval.py score "${COMMON[@]}" --work $S --unjudged-union $U/union.jsonl \
        --unjudged-reviews $U/review.json --min-conf $MC --remap off on --auto-mislocalized 0.1 | tail -n 1
    done ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
