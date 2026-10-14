#!/usr/bin/env bash
# FT1r4 frozen CLRNet inference on Town06 H4 v2 captures (from infer_town13x_wsl.sh).
set -euo pipefail
PY=/home/admin_mugen/miniforge3/envs/adas-lane-baselines/bin/python
R4=/mnt/e/FA26AI71_Quan/artifacts/lane/intrusion_next/di_round4_20261002
S=/mnt/e/FA26AI71_Quan/artifacts/lane/intrusion_next/ec_rv3_h4v2_town06_run
A=/mnt/e/FA26AI71_Quan/artifacts/lane/intrusion_next/cs_finetune_arms_20261002
CK=/mnt/d/lane_rv2_v3/r4_clrnet_work/20261002_162042_lr_6e-04_b_16/ckpt/5.pth
PROBE=${PROBE:-/mnt/e/FA26AI71_Quan/lane_worktree/scripts/lane/rv3_h4v2/route_probe_town06_v2.json}
echo "3b49dbdafad46f8c91f52f4c0e71e0d6768c94ba1d8770ba2c37811248fe1e44  $CK" | sha256sum -c -
ROADS=$(python3 -c "import json;d=json.load(open('$PROBE',encoding='utf-8'));print(' '.join(str(r['road_id']) for r in d.get('chosen') or d.get('picked') or []))")
cd "/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"
for w in ClearNoon WetCloudySunset; do
  for r in $ROADS; do
    tag=${w}_r${r}
    "$PY" "$A/ft_runner_v1.py" --model clrnet --ckpt "$CK" \
      --config "$R4/ft_clrnet/clrnet_r18_carla_ft_r4.py" \
      --capture "/mnt/e/lane_rv2_v3/test_town06_$tag" \
      --out "$S/ft_clrnet/town06_$tag"
  done
done
