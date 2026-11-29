#!/bin/bash
# D4 step 3: teacher inference (D1 rfs + ft960) on the POOL split at conf 0.10 -> silver v3 input. Visible window + log.
set -u
PKG="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"
W=~/adas_object_work
A=/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004
OUT=/mnt/d/FA26AI71_d4/teacher_v3
mkdir -p $OUT
python3 - <<'EOF'
import json, collections
c = collections.Counter(json.loads(l).get("split") for l in open("/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004/objects_v2/object_frames.jsonl"))
print("frames per split:", dict(c))
EOF
cd "$PKG/dataset/a73"
$W/.venv/bin/python a73_eval_predict.py --a-root $A --objects $A/objects_v2/object_frames.jsonl --split pool \
  --model d1_rfs=$W/results_finetune/result_yolov8s_ft960rfs_seed17.json \
  --model ft960=$W/results_finetune/result_yolov8s_ft960_seed17.json \
  --imgsz 960 --conf 0.10 --half --out $OUT/pool_preds_c010.jsonl 2>&1 | grep -v -i warn | tee $OUT/teacher_pool.log
echo "== exit ${PIPESTATUS[0]}" | tee -a $OUT/teacher_pool.log
wc -l $OUT/pool_preds_c010.jsonl
