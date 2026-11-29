#!/bin/bash
# R9: wait until both YOLOv8s seed runs (R2) wrote their result json, then train the 3 human-only ablation jobs (fold A).
while [ ! -f /mnt/d/FA26AI71_d4/results_seeds/result_yolov8s_seed29.json ] || [ ! -f /mnt/d/FA26AI71_d4/results_seeds/result_yolov8s_seed43.json ]; do
  echo "$(date +%T) waiting for R2 seed runs"; sleep 600
done
bash "/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang/docker/d4-train/run_native.sh" --machine m1_quan \
  --pack /mnt/f/d4/d4_pack_v2 --bdd ~/adas_object_work/datasets/bdd100k_det_yolo \
  --parent /mnt/d/FA26AI71_d4/d1_rfs_best.pt --out /mnt/d/FA26AI71_d4/runs_foldA_d4h --jobs-prefix d4h_ --step run
