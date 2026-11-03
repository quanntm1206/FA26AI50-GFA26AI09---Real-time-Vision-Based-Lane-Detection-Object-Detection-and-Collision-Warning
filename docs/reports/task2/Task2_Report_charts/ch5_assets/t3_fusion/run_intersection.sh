#!/usr/bin/env bash
PY=~/adas_object_work/.venv/bin/python; export PYTHONUTF8=1
R=/mnt/e/wt_khang_proto; G="$R/Phân chia/Khang/adas-geodepth"
export PYTHONPATH="$G/src:$R/src" KITTI_TRACKING_ROOT="/mnt/e/Đồ án/data/canonical/KITTI/Tracking"
cd /mnt/e/FA26AI71_Quan/artifacts/t3_range_fusion_20261016
$PY fusion_intersection.py ~/khang_proto_v1/kitti21_outputs fusion_intersection_v1.json
