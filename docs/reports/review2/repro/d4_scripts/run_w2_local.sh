#!/bin/bash
# W2 runs on this PC (pre-registered: docs/reports/review2/w2_w3_preregistration.md, jobs_w2.json). Resume-safe: re-run.
#   JOBS="w2_r1_foldA_s17 ..." bash run_w2_local.sh      (default: R1 then R3 all folds/seeds, then R2 exploratory)
set -u
PY=~/adas_object_work/.venv/bin/python
X="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"
D=/mnt/d/FA26AI71_d4
PACK=$D/d4_pack_v1
grep -q bc909ee2996eec152c0a886f295b69dbe567a3f5941346555e1052f00d75c63f $PACK/pack_index.json.sha256.json || { echo "wrong pack"; exit 1; }
cd "$X/machine/exp"
ALL=""; for c in r1 r3; do for f in A B; do for s in 17 29 43; do ALL="$ALL w2_${c}_fold${f}_s$s"; done; done; done
JOBS=${JOBS:-"$ALL w2_r2_foldA_s17 w2_r2_foldB_s17"}
WORKERS=${WORKERS:-4}
for J in $JOBS; do
  O=$D/runs_w2/$J
  [ -f $O/result.json ] && { echo "done already $J"; continue; }
  R=(); [ -f $O/weights/last.pt ] && R=(--resume)
  echo "=== $J $(date)"
  $PY train_d4.py --job $J --jobs "$X/docker/d4-train/jobs_w2.json" --pack $PACK \
    --bdd ~/adas_object_work/datasets/bdd100k_det_yolo --parent $D/d1_rfs_best.pt --out $O --workers $WORKERS "${R[@]}" || exit 1
done
echo "ALL DONE $(date)"
