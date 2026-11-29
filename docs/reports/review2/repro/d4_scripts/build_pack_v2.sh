#!/bin/bash
set -euo pipefail
PY="$HOME/adas_object_work/.venv/bin/python"
"$PY" "/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang/dataset/a73/a73_d4_pack.py" \
  --human /mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004/d4/human_pack_v1 \
  --silver /mnt/d/FA26AI71_d4/silver_v4 \
  --anon-h /mnt/f/d4/anon_h_v2 \
  --anon-s /mnt/f/d4/anon_s \
  --bdd-rfs-list /mnt/f/d4/d4_pack_v1/bdd_rfs_names.txt \
  --long-side 1280 \
  --out /mnt/f/d4/d4_pack_v2
