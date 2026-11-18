#!/bin/bash
# a73_adapt X2 (protocol docs/reports/object/a73_adapt_v1.json): D-d data + D1 pseudo-labels of A73 sessions outside fold B.
# WSL Ubuntu-E. Every step is skip-if-done, so after a crash or power loss just run it again:
#   bash object_rv2/a73_adapt/run_x2.sh
# 1. pseudo_labels.py (skipped when pseudo.done exists)  2. X2_s17: train, val, tflite, val_tflite, foldb
# 3. seeds 29 and 43 ONLY if X2_s17 alone passes keep_bdd and fold B AP7 >= D-b + 0.03 (a73_adapt.py x2_check, else x2_stop.json)
# 4. gate.   x2.done is written at the end, also when stopped by the X2_s17 rule or by a refused pseudo-label step.
# A crash (training, export) leaves no x2.done: run the script again.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P=~/adas_object_work/.venv/bin/python
PX=~/e5_export_venv/bin/python
OUT=/mnt/d/FA26AI71_d4/out/a73_adapt
L=$OUT/run_x2.log
mkdir -p "$OUT"
cd "$HERE" || exit 1
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L" >&2; }

run_one() {
  local R=$1
  log "=== $R train"
  $P a73_adapt.py train --run "$R" 2>&1 | tee -a "$OUT/${R}_train.log" | grep -E "^ *[0-9]+/30 .*100%|done already|DEVIATION|Error" | tail -n 3
  [ -f "$OUT/$R/train.done" ] || { log "STOP: $R training did not finish (see ${R}_train.log); re-run run_x2.sh"; return 1; }
  $P a73_adapt.py val --run "$R" 2>&1 | tail -n 1 | tee -a "$L"
  $PX a73_adapt.py tflite --run "$R" 2>&1 | tee -a "$OUT/${R}_tflite_export.log" | grep -E "DEVIATION|Error" | tee -a "$L"
  $PX a73_adapt.py val_tflite --run "$R" 2>&1 | grep -E "tflite mAP50|DEVIATION|Error" | tee -a "$L"
  $P a73_adapt.py foldb --run "$R" 2>&1 | tail -n 1 | tee -a "$L"
  [ -f "$OUT/$R/foldb.json" ] || { log "STOP: $R fold B scoring did not finish"; return 1; }
}

finish() { touch "$OUT/x2.done"; log "X2 FINISHED ($1)"; }

[ -x "$P" ] && [ -x "$PX" ] || { log "STOP: missing venv ($P / $PX)"; exit 1; }

# 1. pseudo-labels (disk check and fold B overlap check are inside; a refusal is final, so it is recorded and ends the run)
if [ ! -f "$OUT/pseudo/pseudo.done" ]; then
  log "=== pseudo labels"
  MSG=$($P pseudo_labels.py --out "$OUT/pseudo" 2>&1 | tee -a "$OUT/pseudo_labels.log" | tail -n 3)
  if [ ! -f "$OUT/pseudo/pseudo.done" ]; then
    log "pseudo labels refused or failed: $MSG"
    printf '{"reason": "pseudo_labels_failed", "detail": %s}\n' "$($P -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$MSG")" > "$OUT/x2_stop.json"
    finish "pseudo labels stopped"
    exit 0
  fi
fi

# 2. X2_s17, then the stop rule (exit 0 = continue, 3 = stop and x2_stop.json written)
run_one X2_s17 || exit 1
$P a73_adapt.py x2_check | tee -a "$L" >&2
RC=${PIPESTATUS[0]}
if [ "$RC" -eq 0 ]; then
  for R in X2_s29 X2_s43; do
    run_one "$R" || exit 1
  done
  WHY="all seeds"
elif [ "$RC" -eq 3 ]; then
  WHY="stopped by the X2_s17 rule, see x2_stop.json"
else
  log "STOP: x2_check failed with exit code $RC"
  exit 1
fi

# 3. gate
log "=== gate"
$P a73_adapt.py gate | tail -n 1 | tee -a "$L"
finish "$WHY"
