#!/bin/bash
set -euo pipefail
PY="$HOME/adas_object_work/.venv/bin/python"
"$PY" "/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang/dataset/a73/a73_silver_v3.py" \
  --a-root /mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004 \
  --objects /mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004/objects_v2/object_frames.jsonl \
  --teacher /mnt/d/FA26AI71_d4/teacher_v3/teacher.jsonl \
  --guard-seconds 60 \
  --folds /mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004/d4/human_pack_v1/folds.json \
  --human-frames /mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004/d4/human_pack_v1/frames.json \
  --bicycle-policy ignore \
  --out /mnt/d/FA26AI71_d4/silver_v4
