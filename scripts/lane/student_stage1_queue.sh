#!/usr/bin/env bash
# Student stage 1 (phone_lane_ufld_student_protocol_v1): after the curve queue, train seeds 17 29 43 (30 ep, save every 5),
# predict VAL for each saved epoch into its own dir, score full / curve with the official evaluator, keep JSON per epoch.
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate adas-lane-baselines
WT=/mnt/e/wt_lane_student; C="/mnt/e/Đồ án/data/canonical/CULane"; B=/mnt/d/FA26AI71_lane_student; LOG=$B/student_queue.log
mkdir -p $B/results $B/pred
# priority (user 2026-11-05): run now; the curve queue is paused with its STOP flag and waits for this
until ! pgrep -f "lane_curve/train_queue.sh" >/dev/null || grep -q "QUEUE DONE" /mnt/d/FA26AI71_lane_curve/train_queue.log; do sleep 120; done
for s in 17 29 43; do
  R=$B/stage1_seed$s
  [[ -f $B/STOP ]] && { echo "$(date -Is) STOP" | tee -a $LOG; exit 0; }
  if [[ ! -f $R/ep30.pth ]]; then
    echo "$(date -Is) TRAIN stage1 seed $s" | tee -a $LOG
    python $WT/scripts/lane/train_ufldv2_student.py --culane "$C" --out $R --seed $s --epochs 30 --workers 2 >> $R.train.log 2>&1
  fi
  for ck in $R/ep*.pth; do
    e=$(basename $ck .pth); out=$B/results/stage1_seed${s}_$e.json; P=$B/pred/stage1_seed${s}_$e
    [[ -f $out ]] && continue
    python $WT/scripts/lane/train_ufldv2_student.py --predict $ck --culane "$C" --list list/val.txt --pred-out $P --workers 2 >> $LOG 2>&1
    CULANE_ROOT="$C" python $WT/scripts/lane/eval_subset.py --pred $P --lists "full=$C/list/val.txt" curve=/mnt/d/FA26AI71_lane_curve/c0/val_curve.txt --out $out \
      | python -c "import json,sys;d=json.load(sys.stdin);print('$s $e', round(d['full']['f1'],4), round(d['curve']['f1'],4))" | tee -a $LOG
  done
done
echo "$(date -Is) STUDENT STAGE1 DONE" | tee -a $LOG
rm -f /mnt/d/FA26AI71_lane_curve/STOP && bash /mnt/d/FA26AI71_lane_curve/start_gpu_queues.sh