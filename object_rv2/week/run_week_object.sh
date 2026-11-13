#!/bin/bash
# Week object job runner (WSL). Usage: run_week_object.sh <O2_s17|O2_s29|O2_s43|O3|O3c>
# Protocol docs/reports/week/object_week_protocol_v1.json. Resumes: every step skips when its output exists.
set -euo pipefail
JOB=$1
HERE="$(cd "$(dirname "$0")" && pwd)"
TRAIN_PY=~/adas_object_work/.venv/bin/python
EXPORT_PY=~/e5_export_venv/bin/python
export PYTHONUTF8=1 YOLO_AUTOINSTALL=false
OUT=/mnt/d/FA26AI71_d4/week/$JOB
mkdir -p "$OUT"
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }
[ "$(free_gb /mnt/d)" -ge 1 ] || { echo "STOP: D: < 1 GB free"; exit 3; }
[ "$(free_gb /mnt/e)" -ge 2 ] || { echo "STOP: E: < 2 GB free (WSL vhdx lives on E:)"; exit 3; }
$TRAIN_PY - <<'EOF'
import onnxruntime as o, sys
p = o.get_available_providers()
print("onnxruntime providers", p)
sys.exit(0 if "CUDAExecutionProvider" in p else 4)
EOF
echo "[$(date -u +%FT%TZ)] $JOB train"
$TRAIN_PY "$HERE/week_object.py" train "$JOB"
echo "[$(date -u +%FT%TZ)] $JOB val_pt"
$TRAIN_PY "$HERE/week_object.py" val_pt "$JOB"
case $JOB in O2_*)
  echo "[$(date -u +%FT%TZ)] $JOB export (export venv, CPU)"
  nice -n 10 $EXPORT_PY "$HERE/week_object.py" export "$JOB"
  echo "[$(date -u +%FT%TZ)] $JOB parity A/C (export venv, CPU)"
  nice -n 10 $EXPORT_PY "$HERE/week_object.py" parity "$JOB";;
esac
$TRAIN_PY "$HERE/week_object.py" gate "$JOB"
date -u +%FT%TZ > "$OUT/DONE"
echo "[$(date -u +%FT%TZ)] $JOB DONE"
