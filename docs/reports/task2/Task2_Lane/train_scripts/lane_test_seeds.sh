#!/bin/bash
# CULane test (official evaluator) for the validation-frozen confirm-seed checkpoints, reporting only (selection unchanged).
P="/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"
Q=/mnt/e/FA26AI71_Quan/artifacts/experiments
PY=~/miniforge3/envs/adas-lane-baselines/bin/python
export PYTHONPATH=/mnt/e/FA26AI71_Quan/lane_worktree/src
cd /mnt/e/FA26AI71_Quan/lane_worktree
run() {  # model run_id
  M=$1; R=$2
  if [ -f $Q/$R/finalization/test_evaluation_report.json ]; then echo "== $R already has a test report"; return; fi
  S=$Q/$R/validation/checkpoint_selection.json
  CK=$($PY -c "import json;print(json.load(open('$S'))['checkpoint'])")
  CF=$($PY -c "import json;print(json.load(open('$S'))['config'])")
  echo "== $(date +%H:%M) $R  $CK"
  $PY scripts/finalize_quan_lane_culane.py --model $M --project-root "$P" --data-root "/mnt/e/Đồ án/data" \
    --artifact-root /mnt/e/FA26AI71_Quan/artifacts --run-id $R --checkpoint "$CK" --config "$CF" --batch-size 8 --workers 4 \
    2>&1 | grep -v "Warning\|warn" | tail -30
}
run laneatt laneatt_confirm_seed29
run laneatt laneatt_confirm_seed43
run clrnet clrnet_confirm_seed17
run clrnet clrnet_confirm_seed29
run clrnet clrnet_confirm_seed43
echo "== all done $(date +%H:%M)"
