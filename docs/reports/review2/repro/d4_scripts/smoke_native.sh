#!/bin/bash
# Native (WSL venv) run of the same d4_job.py smoke the container runs; mini BDD on D:, output on F:.
set -u
D=/mnt/d/d4_work/data/bdd100k_det_yolo
sed -e "s#^path:.*#path: $D#" $D/data_container.yaml > /mnt/f/d4/mini_native.yaml
cd "/mnt/e/wt_d4"
~/adas_object_work/.venv/bin/python "Phân chia/Integration_Triet_Khang/docker/d4-train/d4_job.py" smoke \
  --parent /mnt/d/FA26AI71_d4/d1_rfs_best.pt --data /mnt/f/d4/mini_native.yaml --out /mnt/f/d4/smoke_native 2>&1 | tail -25
echo "== exit ${PIPESTATUS[0]}"
