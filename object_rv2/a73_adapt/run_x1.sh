#!/bin/bash
# a73_adapt X1 (protocol docs/reports/object/a73_adapt_v1.json): D-d recipe with seeds 29 and 43, then the gate.
# WSL Ubuntu-E. Every step is skip-if-done, so after a crash or power loss just run it again:
#   bash object_rv2/a73_adapt/run_x1.sh
# Per run: train -> val (BDD val 7-class mAP50, best.pt) -> tflite fp16 544x960 -> val_tflite -> foldb (A73 fold B AP7).
# Output: /mnt/d/FA26AI71_d4/out/a73_adapt/<run>/ ; gate: /mnt/d/FA26AI71_d4/out/a73_adapt/gate.json (last stdout line = JSON).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P=~/adas_object_work/.venv/bin/python          # train, val, foldb, gate (ultralytics 8.4.171)
PX=~/e5_export_venv/bin/python                 # TFLite fp16 export + TFLite val (ultralytics 8.4.82)
OUT=/mnt/d/FA26AI71_d4/out/a73_adapt
L=$OUT/run_x1.log
mkdir -p "$OUT"
cd "$HERE" || exit 1
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L" >&2; }

run_one() {
  local R=$1
  log "=== $R train"
  $P a73_adapt.py train --run "$R" 2>&1 | tee -a "$OUT/${R}_train.log" | grep -E "^ *[0-9]+/30 .*100%|done already|DEVIATION|Error" | tail -n 3
  [ -f "$OUT/$R/train.done" ] || { log "STOP: $R training did not finish (see ${R}_train.log); re-run run_x1.sh"; return 1; }
  $P a73_adapt.py val --run "$R" 2>&1 | tail -n 1 | tee -a "$L"
  $PX a73_adapt.py tflite --run "$R" 2>&1 | tee -a "$OUT/${R}_tflite_export.log" | grep -E "DEVIATION|Error" | tee -a "$L"
  $PX a73_adapt.py val_tflite --run "$R" 2>&1 | grep -E "tflite mAP50|DEVIATION|Error" | tee -a "$L"
  $P a73_adapt.py foldb --run "$R" 2>&1 | tail -n 1 | tee -a "$L"
  [ -f "$OUT/$R/foldb.json" ] || { log "STOP: $R fold B scoring did not finish"; return 1; }
}

[ -x "$P" ] && [ -x "$PX" ] || { log "STOP: missing venv ($P / $PX)"; exit 1; }
FREE=$(df --output=avail -BG /mnt/d | tail -1 | tr -dc 0-9)
[ "$FREE" -ge 10 ] || { log "STOP: D: free ${FREE} GB < 10 GB"; exit 1; }
for R in X1_s29 X1_s43; do
  run_one "$R" || exit 1
done
log "=== gate"
$P a73_adapt.py gate | tail -n 1 | tee -a "$L"
log "X1 FINISHED"
