#!/bin/bash
# D4-7c local runs (m1_quan): fold A seeds 17, 29 — pre-registered (docs/reports/review2/d4_7c_preregistration.md).
# Same pack as the 10-class D4 fold A runs (/mnt/f/d4/d4_pack_v1, index sha bc909ee2). Resume-safe: re-run this script.
set -u
PY=~/adas_object_work/.venv/bin/python
X="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"
D=/mnt/d/FA26AI71_d4
PACK=$D/d4_pack_v1                          # copy of F:\d4\d4_pack_v1 on D: (auto-mounted; F: USB needs a manual mount)
[ -f $PACK/pack_index.json.sha256.json ] || PACK=/mnt/f/d4/d4_pack_v1
[ -f $PACK/pack_index.json.sha256.json ] || { echo "F: not mounted in WSL: run  wsl -u root mount -t drvfs F: /mnt/f"; exit 1; }
grep -q bc909ee2996eec152c0a886f295b69dbe567a3f5941346555e1052f00d75c63f $PACK/pack_index.json.sha256.json || { echo "wrong pack"; exit 1; }
cd "$X/machine/exp"
JOBS=${JOBS:-"d4_7c_foldA_s17_maskon d4_7c_foldA_s29_maskon"}   # seed 43 (addendum 2): JOBS="d4_7c_foldA_s43_maskon d4_7c_foldB_s43_maskon"
WORKERS=${WORKERS:-4}
for J in $JOBS; do
  O=$D/runs_7c/$J
  [ -f $O/result.json ] && { echo "done already $J"; continue; }
  R=(); [ -f $O/weights/last.pt ] && R=(--resume)
  echo "=== $J $(date)"
  $PY train_d4.py --job $J --jobs "$X/docker/d4-train/jobs_7c.json" --pack $PACK \
    --bdd ~/adas_object_work/datasets/bdd100k_det_yolo --parent $D/d1_rfs_best.pt --out $O --workers $WORKERS "${R[@]}" || exit 1
done
echo "ALL DONE $(date)"
