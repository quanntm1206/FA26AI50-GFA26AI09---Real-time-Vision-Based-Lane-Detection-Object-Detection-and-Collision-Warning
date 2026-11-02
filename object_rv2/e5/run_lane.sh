#!/bin/bash
# E5 Part L (WSL). Anchor (reference CLRNet-R18 800x320 on CULane VAL) -> L-a 640x256 train (resume-safe) -> VAL of the last
# epoch -> ONNX export with the deployed I/O layout. CULane test is never evaluated.
# Uses the repository-root scripts/train_official_lane.sh (the version that produced the reference checkpoint: val split
# 'val', no in-training test evaluation). The older copy under 'Phân chia/Quân/scripts' still evaluates on CULane test
# every epoch, which the E5 brief forbids -> logged as a deviation.
set -u
R="/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"
E5=/mnt/e/wt_e5/object_rv2/e5
export PATH=$HOME/miniforge3/envs/adas-lane-baselines/bin:$PATH
export PYTHONPATH="$R/src${PYTHONPATH:+:$PYTHONPATH}"
export ADAS_PROJECT_ROOT="$R" ADAS_DATA_ROOT="/mnt/e/Đồ án/data" ADAS_QUAN_ARTIFACT_ROOT=/mnt/d/FA26AI71_d4/e5_lane
OUT=$(cat /mnt/d/FA26AI71_d4/out/E5_CURRENT); LA=$OUT/L-a; mkdir -p $LA/anchor
P=~/adas_object_work/.venv/bin/python
dev() { $P -c "import sys; sys.path.insert(0,'$E5'); import e5; e5.deviation('$1','$2','$3')"; }
REF_DIR=/mnt/e/FA26AI71_Quan/artifacts/experiments/clrnet_confirm_seed17/output/20260925_071141_lr_6e-04_b_16
REF_ONNX=/mnt/e/FA26AI71_Quan/artifacts/lane/export/validation_review1/clrnet_bestval_20260928/clrnet-r18.onnx
grep -q root_train_script $OUT/deviations.json 2>/dev/null || dev L-a root_train_script "used repository-root scripts/train_official_lane.sh (produced the reference ckpt: val split only, skip_train_validation) instead of the older copy in Phân chia/Quân/scripts, which evaluates CULane test every epoch"

# 0. smoke: a short L-a iteration (3 min, separate run id, not counted)
if [ "${1:-}" = smoke ]; then
  SR=$ADAS_QUAN_ARTIFACT_ROOT/experiments/e5_la_smoke
  [ -f $SR/config/clrnet_r18_culane.py ] || { bash "$R/scripts/train_official_lane.sh" --model clrnet --run-id e5_la_smoke --seed 17 > /dev/null 2>&1; python $E5/e5_lane.py config $SR > /dev/null; }
  (cd "$R/external/lane/clrnet" && timeout 180 python "$R/scripts/run_seeded_python.py" --seed 17 --script "$R/external/lane/clrnet/main.py" \
     -- $SR/config/clrnet_r18_culane.py --gpus 0 --seed 17 --work_dirs $SR/output) > $LA/smoke.log 2>&1
  grep -qiE "epoch|iter|loss" $LA/smoke.log && echo "LANE SMOKE OK" || echo "LANE SMOKE FAILED (L-a/smoke.log)"
  exit 0
fi

# 1. anchor
if [ ! -f $LA/anchor/val_metrics.json ]; then
  python "$R/scripts/freeze_quan_lane_checkpoint.py" --model clrnet --project-root "$R" --data-root "$ADAS_DATA_ROOT" \
    --artifact-root $ADAS_QUAN_ARTIFACT_ROOT --run-id e5_anchor_ref_s17_ep14 --checkpoint $REF_DIR/ckpt/14.pth \
    --config $REF_DIR/config.py --workers 0 > $LA/anchor/freeze.log 2>&1 || { echo "anchor val failed"; tail -5 $LA/anchor/freeze.log; exit 1; }
  python $E5/e5_lane.py metrics $ADAS_QUAN_ARTIFACT_ROOT/experiments/e5_anchor_ref_s17_ep14/validation/checkpoint_selection.json \
    $LA/anchor/val_metrics.json --anchor
fi
grep -q '"anchor_pass": true' $LA/anchor/val_metrics.json || { echo "STOP Part L: anchor F1 outside 0.799 +/- 0.01"; exit 1; }

# 2. L-a train (prepare -> patch config -> run the printed command; resume from the newest ckpt)
RUN=e5_la_640x256_s17; RR=$ADAS_QUAN_ARTIFACT_ROOT/experiments/$RUN
# last trained epoch from total_iter (9 for this config, as in the reference run), not the nominal 14
LASTEP=$([ -f $RR/config/clrnet_r18_culane.py ] && python $E5/e5_lane.py last_epoch $RR/config/clrnet_r18_culane.py || echo 14)
if [ ! -f $RR/train.done ]; then
  if [ ! -f $RR/config/clrnet_r18_culane.py ]; then
    bash "$R/scripts/train_official_lane.sh" --model clrnet --run-id $RUN --seed 17 > $LA/prepare.log 2>&1
    python $E5/e5_lane.py config $RR > /dev/null; cp $RR/config_diff.txt $LA/config_diff.txt
  fi
  LAST=$(ls -t $RR/output/*/ckpt/*.pth 2>/dev/null | head -1)
  RES=(); [ -n "$LAST" ] && RES=(--resume_from "$LAST")
  T0=$(date +%s)
  (cd "$R/external/lane/clrnet" && PYTHONHASHSEED=17 python "$R/scripts/run_seeded_python.py" --seed 17 \
     --script "$R/external/lane/clrnet/main.py" -- $RR/config/clrnet_r18_culane.py --gpus 0 --seed 17 \
     --work_dirs $RR/output "${RES[@]}") 2>&1 | tee -a $LA/train.log | grep -E "epoch: 1[45]|Error" | tail -n 2
  echo $(( $(date +%s) - T0 )) >> $LA/train_wall_s_sessions.txt
  N=$(ls $RR/output/*/ckpt/$LASTEP.pth 2>/dev/null | wc -l)
  [ "$N" -ge 1 ] && touch $RR/train.done || { echo "STOP: L-a not finished (no ckpt/$LASTEP.pth); re-run"; exit 1; }
fi
CK=$(ls $RR/output/*/ckpt/$LASTEP.pth | head -1); CFG=$(dirname $(dirname $CK))/config.py

# 3. VAL of the last epoch (pre-registered primary; no val-based selection)
if [ ! -f $LA/val_metrics.json ]; then
  python "$R/scripts/freeze_quan_lane_checkpoint.py" --model clrnet --project-root "$R" --data-root "$ADAS_DATA_ROOT" \
    --artifact-root $ADAS_QUAN_ARTIFACT_ROOT --run-id $RUN --checkpoint $CK --config $CFG --workers 0 > $LA/freeze.log 2>&1 \
    || { echo "L-a val failed"; tail -5 $LA/freeze.log; exit 1; }
  python $E5/e5_lane.py metrics $RR/validation/checkpoint_selection.json $LA/val_metrics.json
fi

# 4. ONNX (same exporter + opset 18 as the deployed model) and I/O comparison
if [ ! -f $LA/io_compare.json ]; then
  python $E5/e5_lane.py candidate $RR/validation/checkpoint_selection.json $RUN $LA/export_candidate.json
  python "$R/scripts/export_quan_lane_onnx.py" --model clrnet --project-root "$R" --data-root "$ADAS_DATA_ROOT" \
    --comparison-json $LA/export_candidate.json --output-root $LA/onnx > $LA/export.log 2>&1 || { echo "export failed"; tail -5 $LA/export.log; }
  NEW=$(ls $LA/onnx/*.onnx | head -1)
  python $E5/e5_lane.py compare $REF_ONNX $NEW $CK $CFG $LA/io_compare.json
fi
cp -u $CK $LA/best.pth; cp -u $CFG $LA/config.py
echo "PART L DONE: $(cat $LA/val_metrics.json)"
