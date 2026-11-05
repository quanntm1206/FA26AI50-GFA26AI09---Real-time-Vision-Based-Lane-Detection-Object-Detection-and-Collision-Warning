#!/usr/bin/env bash
# lane_curve_protocol_v1 training queue: C1 laneiou seeds 17 29 43, then C2 rfs seeds 17 29 43.
# Per run: train (15 ep) -> freeze final ckpt 14.pth on VAL (official evaluator) -> eval_subset full/curve/straight.
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate adas-lane-baselines
WT=/mnt/e/wt_lane_student
export ADAS_PROJECT_ROOT="/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"
export PYTHONPATH="$ADAS_PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export ADAS_DATA_ROOT="/mnt/e/Đồ án/data"
export ADAS_QUAN_ARTIFACT_ROOT=/mnt/d/FA26AI71_lane_curve/artifacts
export CLRNET_CURVE_SCORES=/mnt/d/FA26AI71_lane_curve/c0/train_curve_scores.json
export CLRNET_CURVE_THR=$(python -c "import json;print(json.load(open('/mnt/d/FA26AI71_lane_curve/c0/c0_split.json'))['threshold_px'])")
C="$ADAS_DATA_ROOT/canonical/CULane"
LOG=/mnt/d/FA26AI71_lane_curve/train_queue.log
mkdir -p "$ADAS_QUAN_ARTIFACT_ROOT/experiments"
for job in laneiou:17 laneiou:29 laneiou:43 rfs:17 rfs:29 rfs:43; do
  v=${job%%:*}; s=${job##*:}; id=clrnet_${v}_seed$s; R=$ADAS_QUAN_ARTIFACT_ROOT/experiments/$id
  [[ -f /mnt/d/FA26AI71_lane_curve/results/$id.json ]] && { echo "$(date -Is) skip $id" | tee -a $LOG; continue; }
  [[ -f /mnt/d/FA26AI71_lane_curve/STOP ]] && { echo "$(date -Is) STOP" | tee -a $LOG; exit 0; }
  echo "$(date -Is) TRAIN $id" | tee -a $LOG
  ck=$(ls -d $R/output/*/ckpt/14.pth 2>/dev/null | head -1 || true)
  for attempt in $(seq 1 20); do
    ck=$(ls -d $R/output/*/ckpt/14.pth 2>/dev/null | head -1 || true); [[ -n "$ck" ]] && break
    last=$(ls -t $R/output/*/ckpt/*.pth 2>/dev/null | grep -v aborted | head -1 || true)
    res=(); [[ -n "$last" ]] && res=(--resume "$last") && echo "$(date -Is) RESUME $id from $last" | tee -a $LOG
    bash $WT/scripts/train_official_lane.sh --model clrnet --run-id $id --seed $s --variant $v --workers ${CLRNET_WORKERS:-2} "${res[@]}" --execute >> $R.train.log 2>&1 || echo "$(date -Is) train exit $? (attempt $attempt)" | tee -a $LOG
  done
  ck=$(ls -d $R/output/*/ckpt/14.pth | head -1)
  cfg=$(dirname $(dirname $ck))/config.py
  echo "$(date -Is) FREEZE $id $ck" | tee -a $LOG
  python "$ADAS_PROJECT_ROOT/scripts/freeze_quan_lane_checkpoint.py" --model clrnet --project-root "$ADAS_PROJECT_ROOT" --data-root "$ADAS_DATA_ROOT" \
    --artifact-root $ADAS_QUAN_ARTIFACT_ROOT --run-id $id --checkpoint $ck --config $cfg --seed $s --batch-size 8 --workers 0 2>&1 | tail -5 | tee -a $LOG
  pred=$(ls -d $R/validation/14-*/predictions | head -1)
  mkdir -p /mnt/d/FA26AI71_lane_curve/results
  python $WT/scripts/lane/eval_subset.py --pred $pred --lists "full=$C/list/val.txt" curve=/mnt/d/FA26AI71_lane_curve/c0/val_curve.txt \
    straight=/mnt/d/FA26AI71_lane_curve/c0/val_straight.txt --out /mnt/d/FA26AI71_lane_curve/results/$id.json | tee -a $LOG
done
echo "$(date -Is) QUEUE DONE" | tee -a $LOG