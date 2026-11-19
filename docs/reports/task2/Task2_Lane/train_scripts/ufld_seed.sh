#!/bin/bash
# UFLD-R18 CULane extra seeds for Task 2 mean±std (same cfg as ufld_screen_seed17). $1 = seed
S=$1
R="/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"
O=/mnt/d/FA26AI71_lane_seeds/ufld_seed$S
mkdir -p $O/output
cd "$R/external/lane/ufld"
nohup ~/miniforge3/envs/adas-lane-baselines/bin/python /mnt/e/FA26AI71_Quan/lane_worktree/scripts/run_seeded_python.py --seed $S \
  --script "$R/external/lane/ufld/train.py" -- "$R/external/lane/ufld/configs/culane.py" \
  --data_root "/mnt/e/Đồ án/data/canonical/CULane" --log_path $O/output --note _ufld_seed$S > $O/train.log 2>&1 &
P=$!
echo $P > $O/pid
nohup python3 ~/khang_proto_v1/ufld_prune.py $O/output $P 2 > $O/prune.log 2>&1 &
echo started seed $S pid $P
