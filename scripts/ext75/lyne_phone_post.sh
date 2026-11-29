#!/usr/bin/env bash
# addendum 75c post-processing: fill gaps (75a) -> blind supplementary label batch z75 (new LYNE_PHONE onsets) -> phone side-by-side clips.
set -euo pipefail
cd /mnt/e/wt_app_test
PY=/home/admin_mugen/adas_exp/.venv/bin/python
A=/mnt/e/week_runs/a75
$PY scripts/ext75/fill_gaps.py --src /mnt/f/a75_runs/LYNE_PHONE/a73/replay --dst /mnt/f/a75_runs/_filled/LYNE_PHONE
for m in label_map_private label_map_private_b2; do [ -f $A/$m.csv.before_b3 ] || cp $A/$m.csv $A/$m.csv.before_b3; done
$PY scripts/ext75/label_supplement.py --system LYNE_PHONE=/mnt/f/a75_runs/_filled/LYNE_PHONE \
  --main-map $A/label_map_private.csv --main-map $A/label_map_private_b2.csv \
  --out /mnt/c/a75_label_b3 --private $A/label_map_private_b3.csv --prefix z75 --key label_a75_b3
bash scripts/ext75/sbs_all.sh phone
echo LYNE_POST_DONE
