#!/usr/bin/env bash
# One-command runner for the Object part on THIS machine branch (Linux / WSL). Same steps as run_machine.ps1.
#   bash run_machine.sh --det-zip /data/bdd100k_det_yolo_v1.zip [--seg-zip /data/bdd100k_insseg_yolo_v1.zip] --author Triet
#        [--work-dir ~/adas_object_work] [--device 0] [--batch 8 only on OOM] [--skip-smoke] [--skip-install]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; PKG="$(dirname "$HERE")"
DET_ZIP=""; SEG_ZIP=""; AUTHOR=""; WORK="$HOME/adas_object_work"; DEVICE=0; BATCH=0; SMOKE=1; INSTALL=1
while [ $# -gt 0 ]; do case "$1" in
  --det-zip) DET_ZIP="$2"; shift 2;; --seg-zip) SEG_ZIP="$2"; shift 2;; --author) AUTHOR="$2"; shift 2;;
  --work-dir) WORK="$2"; shift 2;; --device) DEVICE="$2"; shift 2;; --batch) BATCH="$2"; shift 2;;
  --skip-smoke) SMOKE=0; shift;; --skip-install) INSTALL=0; shift;; *) echo "unknown arg $1"; exit 2;; esac; done
[ -n "$DET_ZIP" ] && [ -n "$AUTHOR" ] || { echo "usage: --det-zip ZIP --author NAME [--seg-zip ZIP]"; exit 2; }
SYS_PY="$(command -v python3.11 || true)"
MACHINE="$(python3 -c "import json;print(json.load(open('$HERE/THIS_MACHINE.json'))['machine'] or '')")"
[ -n "$MACHINE" ] || { echo "This branch has no machine: checkout object/machine-1-light-yolov10s | object/machine-2-medium-yolo11s | object/machine-3-heavy-yolov8s"; exit 2; }
mapfile -t MODELS < <(python3 -c "import json;print('\n'.join(json.load(open('$PKG/protocol/machine_assignment_v1.json'))['machines']['$MACHINE']['train']))")
echo "Machine: $MACHINE -> models: ${MODELS[*]}"
RESULTS="$WORK/results_$MACHINE"; mkdir -p "$RESULTS"; STAMP="$(date +%Y%m%d_%H%M%S)"
exec > >(tee -a "$RESULTS/run_$STAMP.log") 2>&1
if [ ! -x "$WORK/.venv/bin/python" ]; then
  [ -n "$SYS_PY" ] || { echo "python3.11 not found: install Python 3.11, then re-run"; exit 2; }
  "$SYS_PY" -m venv "$WORK/.venv"
fi
PY="$WORK/.venv/bin/python"
if [ "$INSTALL" = 1 ]; then
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
  "$PY" -m pip install -r "$PKG/env/requirements-integration.txt"
fi
ENV_JSON="$WORK/gate_env_$STAMP.json"
"$PY" "$PKG/gates/gate_env.py" --out "$ENV_JSON" || { echo "ENV-01 failed - see $ENV_JSON and env/README.md"; exit 3; }
DATASETS="$WORK/datasets"
DET_YAML="$("$PY" "$HERE/setup_pack.py" --zip "$DET_ZIP" --dest "$DATASETS" | tail -1)"
SEG_YAML=""
if printf '%s\n' "${MODELS[@]}" | grep -q -- '-seg$'; then
  if [ -n "$SEG_ZIP" ] && [ -f "$SEG_ZIP" ]; then SEG_YAML="$("$PY" "$HERE/setup_pack.py" --zip "$SEG_ZIP" --dest "$DATASETS" | tail -1)"
  else echo "WARNING: no --seg-zip: segmentation models skipped (SEG-01/02 stay PENDING). See dataset/BDD100K_INSSEG.md"; fi
fi
EXTRA=(--device "$DEVICE"); [ "$BATCH" -gt 0 ] && EXTRA+=(--batch "$BATCH")
cd "$RESULTS"   # official pretrained weights download here; their sha256 goes into the result JSON
[ "$SMOKE" = 1 ] && "$PY" "$HERE/train_handoff.py" --model "${MODELS[0]}" --data "$DET_YAML" --pack-zip "$DET_ZIP" --out "$RESULTS" --smoke "${EXTRA[@]}"
for m in "${MODELS[@]}"; do
  if [[ "$m" == *-seg ]]; then
    [ -n "$SEG_YAML" ] || continue
    "$PY" "$HERE/train_handoff.py" --model "$m" --data "$SEG_YAML" --pack-zip "$SEG_ZIP" --out "$RESULTS" --resume "${EXTRA[@]}"
  else
    "$PY" "$HERE/train_handoff.py" --model "$m" --data "$DET_YAML" --pack-zip "$DET_ZIP" --out "$RESULTS" --resume "${EXTRA[@]}"
  fi
done
SUB="$WORK/handoff_${MACHINE}_$STAMP"
"$PY" "$HERE/submission_tools.py" make --machine "$MACHINE" --results "$RESULTS" --env-json "$ENV_JSON" --out "$SUB" --author "$AUTHOR"
"$PY" "$PKG/gates/gate_handoff.py" --role "$MACHINE" --submission "$SUB" --out "$SUB.gate_report.json" || true
echo "DONE. Send: $SUB (+ $SUB.gate_report.json) and the best.pt files listed in its manifest external_files."
