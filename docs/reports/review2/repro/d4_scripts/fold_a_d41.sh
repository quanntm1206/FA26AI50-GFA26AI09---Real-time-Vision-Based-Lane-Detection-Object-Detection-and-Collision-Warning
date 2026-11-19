#!/bin/bash
bash "/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang/docker/d4-train/run_native.sh" --machine m1_quan --pack /mnt/f/d4/d4_pack_v2 --bdd "$HOME/adas_object_work/datasets/bdd100k_det_yolo" --parent /mnt/d/FA26AI71_d4/d1_rfs_best.pt --out /mnt/d/FA26AI71_d4/runs_foldA_d41 --jobs-prefix d41_ --step run 2>&1 | tee /mnt/d/FA26AI71_d4/scripts/fold_a_d41_run.log
