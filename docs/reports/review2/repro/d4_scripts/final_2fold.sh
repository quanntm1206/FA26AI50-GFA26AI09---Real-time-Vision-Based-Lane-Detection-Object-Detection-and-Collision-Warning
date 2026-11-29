#!/bin/bash
# Final D4 decision: fold-A test rescored with the fold-A unjudged review (objects join GT for all models),
# then a73_fold_ap over BOTH folds (fold B final scores from T15). Same settings everywhere.
set -u
PY=~/adas_object_work/.venv/bin/python
PKG="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"
A=/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004
R=$A/eval_review_v1; H=$A/d4/human_pack_v1
WA=/mnt/d/FA26AI71_d4/eval_d4_foldA; WF=/mnt/d/FA26AI71_d4/eval_d4_final_A
REV=("$R/exports/a73_eval_review_p01_partial51.json" $R/exports/drive_20261020/a73_eval_review_p*.json)
mkdir -p $WF/preds $WF/exports
cp $WA/frames_test_*.txt $WF/; cp $WA/preds/* $WF/preds/
cp "/mnt/c/Users/Admin/Downloads/a73_eval_review_puj_A.json" $WF/exports/
cd "$PKG/machine/exp"
$PY d4_eval.py score --a-root $A --objects $A/objects_v2/object_frames.jsonl --union $R/eval_union.jsonl \
  --reviews "${REV[@]}" --human-frames $H/frames.json --work $WF \
  --unjudged-union $WA/pages/unjudged_A.html.union.jsonl --unjudged-reviews $WF/exports/a73_eval_review_puj_A.json \
  --min-conf 0.25 --remap off on --auto-mislocalized 0.1 | tail -3
SB=$(ls /mnt/d/FA26AI71_d4/eval_d4_final_B/scores/*.json | grep -v blurred | grep -v testA)
SA=$(ls $WF/scores/*.json | grep -v blurred | grep -v testB)
$PY a73_fold_ap.py --scores $SA $SB --group-by fold,model,mask --bootstrap 2000 --seed 17 \
  --results /mnt/d/FA26AI71_d4/runs_foldA /mnt/d/FA26AI71_d4/runs_foldB_friend /mnt/d/FA26AI71_d4/eval_d4/d1_bdd_val_same_settings.json \
  --out /mnt/d/FA26AI71_d4/d4_decision_2fold_v1.json | tail -40
