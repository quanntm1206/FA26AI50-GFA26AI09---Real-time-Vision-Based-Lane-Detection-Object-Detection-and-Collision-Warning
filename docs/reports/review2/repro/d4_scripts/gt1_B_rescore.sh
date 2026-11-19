#!/bin/bash
# Re-score GT1 test fold B (pre-unjudged ground truth: review pool only, no unjudged review) with the CURRENT scorer,
# because eval_d4_c025_auto/scores was written by an older scorer without per-frame n_obj_by_class (needed for the
# 7-class AP). Same preds, same settings; sanity: 9-class AP must equal eval_d4_c025_auto (D1 0.6994).
set -eu
PY=~/adas_object_work/.venv/bin/python
PKG="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"; cd "$PKG/machine/exp"
A=/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004; R=$A/eval_review_v1; H=$A/d4/human_pack_v1; D=/mnt/d/FA26AI71_d4
REV=("$R/exports/a73_eval_review_p01_partial51.json" $R/exports/drive_20261020/a73_eval_review_p*.json)
COMMON=(--a-root $A --objects $A/objects_v2/object_frames.jsonl --union $R/eval_union.jsonl --reviews "${REV[@]}" --human-frames $H/frames.json)
S=$D/eval_gt1_B; mkdir -p $S/preds; cp -f $D/eval_d4_c025_auto/frames_test_*.txt $S/
cp -f $D/eval_d4_c025_auto/preds/d1_rfs_testB.jsonl $D/eval_d4_c025_auto/preds/d4_foldA_s*_maskon.jsonl $S/preds/
$PY d4_eval.py score "${COMMON[@]}" --work $S --min-conf 0.25 --remap on --auto-mislocalized 0.1 | tail -n 1
