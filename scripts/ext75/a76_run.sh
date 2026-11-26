#!/bin/bash
# amendment 76 run (as registered). Outputs only under /mnt/e/week_runs/a76.
set -u
PY=/home/admin_mugen/adas_exp/.venv/bin/python
R=/mnt/e/FA26AI71-vision-adas
W=/mnt/e/week_runs/a76
CAL=/mnt/e/week_runs/a58/calib_a73_t11.json
REPLAY=(--variants base --ego-dir /mnt/e/week_runs/ego --calib $CAL --road-dir /mnt/e/week_runs/a59/road --suppress "S12:m=2")
cd $R
rc() { echo "$1 exit $2" | tee -a $W/run_76.exit; }
: > $W/run_76.exit
# V1
$PY scripts/ext75/a76_corridor_lead.py --runs /mnt/e/week_runs/a73/runs_identity --calib $CAL --out $W/V1/lead > $W/V1.log 2>&1; rc V1_lead $?
$PY scripts/phone/warn_rules_replay.py --runs $W/V1/lead --out $W/V1/replay "${REPLAY[@]}" >> $W/V1.log 2>&1; rc V1_replay $?
$PY scripts/ext75/fill_gaps.py --src $W/V1/replay --dst $W/V1/filled >> $W/V1.log 2>&1; rc V1_fill $?
# V2 (lanes already mapped by a76_lane_map.py into $W/V2/lanes)
for d in /mnt/f/a75_runs/OURS_PC/a73/in/T_*; do
  run=$(basename $d); seg=${run#T_}
  read cx v0 H < <($PY -c "import json;c=json.load(open('$CAL'))['$seg'];print(c['cx'],c['v0'],c['H'])")
  $PY scripts/phone/geo_hold_lanes_replay.py --runs $d --lanes $W/V2/lanes --out $W/V2/lead/$run --w 1920 --h 1080 --cx $cx --cy $v0 --cam-h $H \
      --a73-layout >> $W/V2.log 2>&1; rc "V2_lead_$run" $?
done
$PY scripts/phone/warn_rules_replay.py --runs $W/V2/lead --out $W/V2/replay "${REPLAY[@]}" >> $W/V2.log 2>&1; rc V2_replay $?
$PY scripts/ext75/fill_gaps.py --src $W/V2/replay --dst $W/V2/filled >> $W/V2.log 2>&1; rc V2_fill $?
# score (C2 = OURS / OURS_PC rows)
$PY scripts/ext75/a76_score.py --label-export /mnt/e/week_runs/a75_label_rev/labels.csv \
    --label-map docs/reports/final_RP_data/a75_labels/label_map_private.csv --out $W/score_a76.json > $W/score_a76.log 2>&1; rc score $?
