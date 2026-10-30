#!/bin/bash
# Resume W2 after an interruption. 2026-10-30: w2_r1_foldA_s43 OOM-killed in the final val -> --finalize (no training,
# val + result.json) with workers 2; remaining jobs use WORKERS=2 (host RAM 9.9 GB; workers allowed by AGENTS.md).
L=/mnt/d/FA26AI71_d4/runs_w2_train.log
echo "resume $(date)" | tee -a $L
X="/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"; D=/mnt/d/FA26AI71_d4
for J in w2_r1_foldA_s43; do
  O=$D/runs_w2/$J
  if [ ! -f $O/result.json ] && [ -f $O/weights/best.pt ] && [ $(($(wc -l < $O/results.csv)-1)) -ge 12 ]; then
    (cd "$X/machine/exp" && ~/adas_object_work/.venv/bin/python train_d4.py --job $J --jobs "$X/docker/d4-train/jobs_w2.json" \
      --pack $D/d4_pack_v1 --bdd ~/adas_object_work/datasets/bdd100k_det_yolo --parent $D/d1_rfs_best.pt --out $O \
      --workers 2 --finalize) 2>&1 | tail -n 3 | tee -a $L
  fi
done
WORKERS=2 bash /mnt/e/wt_d4/docs/reports/review2/repro/d4_scripts/run_w2_local.sh 2>&1 | tee -a $L
echo "W2 FINISHED $(date)"
exec bash
