#!/usr/bin/env bash
# RT1 (phone_lane_ufld_student_protocol_v1 amendment 2026-11-19): stage2 recipe with grid 200, seed 17, 20 epochs; VAL only.
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate adas-lane-baselines
WT=/mnt/e/wt_lane_student; C="/mnt/e/Đồ án/data/canonical/CULane"; B=/mnt/d/FA26AI71_lane_student; LOG=$B/student_rt1.log
TD=$B/teacher_train; W=${STUDENT_WORKERS:-4}; R=$B/rt1_g200_l0.25_seed17
mkdir -p $B/results $B/pred
[[ -f $B/STOP || -f /mnt/e/week_runs/STOP ]] && { echo "$(date -Is) STOP" | tee -a $LOG; exit 0; }
if [[ ! -f $R/ep20.pth ]]; then
  echo "$(date -Is) TRAIN RT1 grid 200" | tee -a $LOG
  python $WT/scripts/lane/train_ufldv2_student.py --culane "$C" --out $R --seed 17 --epochs 20 --grid 200 --workers $W \
    --save-every 5 --teacher-dir $TD/predictions --distill 0.25 2>&1 | tee -a $R.train.log
fi
for ck in $R/ep*.pth; do
  e=$(basename $ck .pth); out=$B/results/rt1_g200_seed17_$e.json; P=$B/pred/rt1_g200_seed17_$e
  [[ -f $out ]] && continue
  python $WT/scripts/lane/train_ufldv2_student.py --predict $ck --grid 200 --culane "$C" --list list/val.txt --pred-out $P --workers $W >> $LOG 2>&1
  CULANE_ROOT="$C" python $WT/scripts/lane/eval_subset.py --pred $P --lists "full=$C/list/val.txt" curve=/mnt/d/FA26AI71_lane_curve/c0/val_curve.txt --out $out \
    | python -c "import json,sys;d=json.load(sys.stdin);print('RT1 $e', round(d['full']['f1'],4), round(d['curve']['f1'],4))" | tee -a $LOG
done
echo "$(date -Is) RT1 DONE" | tee -a $LOG