#!/usr/bin/env bash
# Student stage 2 (phone_lane_ufld_student_protocol_v1, training.stage2): distillation to the CLRNet teacher
# (clrnet-r18.onnx sha a6f17c53..., app pre/post path, app-path VAL F1 0.805368) on CULane train_gt.
# 1) wait for stage 1 + teacher predictions (DONE), 2) weight sweep {0.25, 0.5, 1.0} on seed 17 only,
# 3) choose weight = best VAL full F1 over saved epochs (ties -> smaller weight), 4) seeds 29 43 with that weight.
# Every saved epoch is predicted + scored on VAL (full / curve); CULane test is never read.
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate adas-lane-baselines
WT=/mnt/e/wt_lane_student; C="/mnt/e/Đồ án/data/canonical/CULane"; B=/mnt/d/FA26AI71_lane_student; LOG=$B/student_stage2.log
TD=$B/teacher_train; W=${STUDENT_WORKERS:-4}
mkdir -p $B/results $B/pred
until grep -q "STUDENT STAGE1 DONE" $B/student_queue.log 2>/dev/null && [[ -f $TD/DONE ]]; do sleep 300; done
echo "$(date -Is) STAGE2 start (teacher $(python -c "import json;print(json.load(open('$TD/meta.json'))['sha256'][:12])"))" | tee -a $LOG

run() { # $1 weight, $2 seed
  local l=$1 s=$2 R=$B/stage2_l$1_seed$2
  [[ -f $B/STOP ]] && { echo "$(date -Is) STOP" | tee -a $LOG; exit 0; }
  if [[ ! -f $R/ep30.pth ]]; then
    echo "$(date -Is) TRAIN stage2 l=$l seed $s" | tee -a $LOG
    python $WT/scripts/lane/train_ufldv2_student.py --culane "$C" --out $R --seed $s --epochs 30 --workers $W \
      --teacher-dir $TD/predictions --distill $l >> $R.train.log 2>&1
  fi
  for ck in $R/ep*.pth; do
    local e=$(basename $ck .pth); local out=$B/results/stage2_l${l}_seed${s}_$e.json P=$B/pred/stage2_l${l}_seed${s}_$e
    [[ -f $out ]] && continue
    python $WT/scripts/lane/train_ufldv2_student.py --predict $ck --culane "$C" --list list/val.txt --pred-out $P --workers $W >> $LOG 2>&1
    CULANE_ROOT="$C" python $WT/scripts/lane/eval_subset.py --pred $P --lists "full=$C/list/val.txt" curve=/mnt/d/FA26AI71_lane_curve/c0/val_curve.txt --out $out \
      | python -c "import json,sys;d=json.load(sys.stdin);print('l=$l s=$s $e', round(d['full']['f1'],4), round(d['curve']['f1'],4))" | tee -a $LOG
  done
}

for l in 0.25 0.5 1.0; do run $l 17; done
CH=$B/results/stage2_weight_choice.json
python - "$B/results" "$CH" <<'PY' | tee -a $LOG
import json, sys, glob, re
from pathlib import Path
res, out = Path(sys.argv[1]), Path(sys.argv[2])
best = {}
for l in ("0.25", "0.5", "1.0"):
    rows = []
    for f in glob.glob(str(res / f"stage2_l{l}_seed17_ep*.json")):
        d = json.load(open(f))
        rows.append((d["full"]["f1"], re.search(r"_(ep\d+)\.json$", f).group(1)))
    best[l] = max(rows)
# best VAL full F1; ties -> smaller weight (dict order is ascending)
choice = max(best, key=lambda k: (round(best[k][0], 6), -float(k)))
json.dump({"rule": "best VAL full F1 over saved epochs, seed 17; ties -> smaller weight", "per_weight": best,
           "chosen": choice}, open(out, "w"), indent=1)
print("WEIGHT CHOICE", choice, best)
PY
L=$(python -c "import json;print(json.load(open('$CH'))['chosen'])")
for s in 29 43; do run $L $s; done
echo "$(date -Is) STUDENT STAGE2 DONE (weight $L)" | tee -a $LOG
