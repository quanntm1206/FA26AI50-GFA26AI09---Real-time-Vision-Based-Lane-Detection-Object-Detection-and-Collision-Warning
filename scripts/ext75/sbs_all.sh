#!/usr/bin/env bash
# amendment 75: side-by-side clips on the 6 phone segments of amendment 74 (sbs_render.py). Usage: bash scripts/ext75/sbs_all.sh [phone]
set -euo pipefail
cd /mnt/e/wt_app_test
PY=/home/admin_mugen/adas_exp/.venv/bin/python
F=/mnt/f/a75_runs/_filled
OUT=/mnt/c/a75_sbs
SEGS=20261004_082052,20261004_092055,20261004_105903,20261004_113904,20261004_124656,20261004_132657
R="$PY scripts/ext75/sbs_render.py --out $OUT --segments $SEGS"
if [ "${1:-}" = "phone" ]; then
  $R --name phone_vs_phone --cols 3 --k 3 --system OURS_PHONE=$F/PHONE_OURS --system NAIVE_PHONE=$F/PHONE_NAIVE --system LYNE_PHONE=$F/LYNE_PHONE
  exit 0
fi
$R --name ourspc_vs_oursphone --cols 2 --k 3 --system OURS_PC=$F/OURS_PC --system OURS_PHONE=$F/PHONE_OURS
$R --name pc_tierB_same_rule --cols 2 --k 2 --system OURS_PC=$F/OURS_PC --system LYNE_B=$F/LYNE --system VCA_B=$F/VCA --system SDI_B=$F/SDI
$R --name pc_native --cols 3 --k 2 --system OURS_PC=$F/OURS_PC --system LYNE_A=$F/LYNE_A --system VCA_A=$F/VCA_A \
   --system OADAS_A=$F/OADAS_A --system OPENPILOT=$F/OP --system FLOWPILOT=$F/FP
echo SBS_PC_DONE
