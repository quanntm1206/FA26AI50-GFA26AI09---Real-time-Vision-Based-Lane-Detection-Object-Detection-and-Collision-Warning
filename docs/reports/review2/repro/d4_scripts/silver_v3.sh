#!/bin/bash
# D4 step 5: teacher union (D1 rfs + ft960, WBF IoU 0.6) -> silver v3 (VN rules, ignore bands, leakage exclusion).
set -eu
PKG="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang/dataset/a73"
A=/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004
H=$A/d4/human_pack_v1
T=/mnt/d/FA26AI71_d4/teacher_v3
PY=~/adas_object_work/.venv/bin/python
cd "$PKG"
$PY a73_teacher_union.py --preds $T/pool_preds_c010.jsonl --models d1_rfs ft960 --iou 0.6 --out $T/teacher.jsonl
$PY a73_silver_v3.py --a-root $A --objects $A/objects_v2/object_frames.jsonl --teacher $T/teacher.jsonl \
  --guard-seconds 60 --folds $H/folds.json --human-frames $H/frames.json --out /mnt/d/FA26AI71_d4/silver_v3
cat /mnt/d/FA26AI71_d4/silver_v3/summary.json
wc -l /mnt/d/FA26AI71_d4/silver_v3/frames.txt
