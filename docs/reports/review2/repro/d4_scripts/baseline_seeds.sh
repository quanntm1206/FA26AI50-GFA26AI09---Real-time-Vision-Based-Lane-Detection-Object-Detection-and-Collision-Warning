#!/bin/bash
# R2 visible window: YOLOv8s BDD baseline seeds 29 and 43 (protocol hyperparameters, seed changed only).
cd ~/adas_object_work && ~/adas_object_work/.venv/bin/python /mnt/d/FA26AI71_d4/scripts/baseline_seeds.py 29 43 2>&1 | tee -a /mnt/d/FA26AI71_d4/results_seeds_run.log
