#!/bin/bash
# Review 2 (checklist "baseline on the group's dataset"): Baseline 1 (YOLOv10-N seed 17) and Baseline 2 / V1 (YOLOv8s
# seed 17, protocol runs, COCO->BDD @640) on A73 test folds A and B. Same A73 protocol as every other model
# (a73_eval_predict @960 FP16 conf 0.05; score min-conf 0.25, IoU 0.5, auto-mislocalized 0.1) and the same merged
# ground truth as eval_all_{A,B} (GT3). D1 s17 is re-scored in the same work dir as a sanity check (must equal eval_all).
# Steps: predict | score | page.   Usage: eval_base.sh predict|score|page
set -eu
PY=~/adas_object_work/.venv/bin/python
PKG="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"; cd "$PKG/machine/exp"
A=/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004; R=$A/eval_review_v1; H=$A/d4/human_pack_v1; D=/mnt/d/FA26AI71_d4
REV=("$R/exports/a73_eval_review_p01_partial51.json" $R/exports/drive_20261020/a73_eval_review_p*.json)
COMMON=(--a-root $A --objects $A/objects_v2/object_frames.jsonl --union $R/eval_union.jsonl --reviews "${REV[@]}" --human-frames $H/frames.json)
W=$D/eval_base
case "$1" in
  predict)
    mkdir -p $W/no_runs; cp -f $D/eval_taskC/frames_test_*.txt $W/
    $PY d4_eval.py predict "${COMMON[@]}" --work $W --runs $W/no_runs \
      --baselines v1=/mnt/e/FA26AI71_Quan/transfer/results_all/result_yolov8s_seed17.json \
      --baselines v10n=$D/results_seeds/yolov10n_c3_rtx4060/result_yolov10n_seed17.json
    ls -l $W/preds ;;
  score)
    for f in A B; do
      [ $f = A ] && SRC=$D/eval_d4_final_A || SRC=$D/eval_d4_final_B2
      S=${W}_$f; mkdir -p $S/preds; cp -f $W/frames_test_*.txt $S/
      cp -f $W/preds/v1_test$f.jsonl $W/preds/v10n_test$f.jsonl $S/preds/
      cp -n $SRC/preds/d1_rfs_test$f.jsonl $S/preds/
      $PY d4_eval.py score "${COMMON[@]}" --work $S --unjudged-union $D/eval_taskC_$f/merged/union.jsonl \
        --unjudged-reviews $D/eval_taskC_$f/merged/review.json --min-conf 0.25 --remap off on --auto-mislocalized 0.1 | tail -n 1
    done ;;
  page)
    for f in A B; do
      S=${W}_$f
      $PY d4_eval.py unjudged-page "${COMMON[@]}" --work $S --fold $f --min-conf 0.25 --auto-mislocalized 0.1 | tail -n 2
    done ;;
  page2)              # baselines are skipped by `d4_eval.py unjudged-page`; same tools as taskC/uj_pages.sh
    for f in A B; do
      S=${W}_$f; P=$S/pages_base; mkdir -p $P; U=()
      for m in v1 v10n; do j=$S/unjudged/${m}_test${f}.jsonl; [ -f $j ] && U+=("${m}_test${f}=$j"); done
      [ -f $P/uj_bl_$f.html ] || $PY "$PKG/dataset/a73/a73_eval_review.py" html-unjudged --a-root $A --out $P/uj_bl_$f.html \
          --page-label ujbl_$f --min-conf 0.25 --auto-mislocalized 0.1 --unjudged "${U[@]}"
      [ -f $P/uj_bl_${f}_draw.html ] || $PY "$PKG/dataset/a73/a73_review_draw.py" --html $P/uj_bl_$f.html --out $P/uj_bl_${f}_draw.html
      python3 -c "import sys,json;r=[json.loads(l) for l in open(sys.argv[1]) if l.strip()];print('fold',sys.argv[2],'frames',len(r),'boxes',sum(len(x.get('clusters') or []) for x in r))" $P/uj_bl_$f.html.union.jsonl $f
    done ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
