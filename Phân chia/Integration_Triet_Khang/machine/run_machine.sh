#!/usr/bin/env bash
# One-command runner for the Object part on THIS machine branch (Linux / WSL). Same steps as run_machine.ps1.
#   bash run_machine.sh --det-zip /data/bdd100k_det_yolo_v2.zip [--seg-zip /data/bdd100k_insseg_yolo_v1.zip] [--vt-car-zip /data/car_type_cls_v2.zip --vt-truck-zip /data/truck_type_cls_v2.zip] [--kitti /data/KITTI/Tracking] --author Triet
#        [--work-dir ~/adas_object_work] [--device 0] [--batch 8 only on OOM] [--workers 4 if RAM is short] [--skip-smoke] [--skip-install] [--skip-preflight]
#   bash run_machine.sh --setup-only --author x      # only venv + deps + env gate (common RTX 4060 machine / base branch)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; PKG="$(dirname "$HERE")"
DET_ZIP=""; SEG_ZIP=""; VT_CAR_ZIP=""; VT_TRUCK_ZIP=""; KITTI=""; AUTHOR=""; WORK="$HOME/adas_object_work"; DEVICE=0; BATCH=0; WORKERS=0
SMOKE=1; INSTALL=1; PREFLIGHT=1; SETUP_ONLY=0; BASELINE_V10N=0
while [ $# -gt 0 ]; do case "$1" in
  --det-zip) DET_ZIP="$2"; shift 2;; --seg-zip) SEG_ZIP="$2"; shift 2;; --vt-car-zip) VT_CAR_ZIP="$2"; shift 2;; --vt-truck-zip) VT_TRUCK_ZIP="$2"; shift 2;; --kitti) KITTI="$2"; shift 2;;
  --author) AUTHOR="$2"; shift 2;; --work-dir) WORK="$2"; shift 2;; --device) DEVICE="$2"; shift 2;; --batch) BATCH="$2"; shift 2;; --workers) WORKERS="$2"; shift 2;;
  --skip-smoke) SMOKE=0; shift;; --skip-install) INSTALL=0; shift;; --skip-preflight) PREFLIGHT=0; shift;;
  --setup-only) SETUP_ONLY=1; shift;; --baseline-v10n) BASELINE_V10N=1; shift;;
  *) echo "unknown arg $1"; exit 2;; esac; done
[ -n "$AUTHOR" ] || { echo "usage: --det-zip ZIP --author NAME [--seg-zip ZIP] [--kitti DIR] | --setup-only --author NAME"; exit 2; }
MACHINE="$(python3 -c "import json;print(json.load(open('$HERE/THIS_MACHINE.json'))['machine'] or '')")"
if [ -z "$MACHINE" ] && [ "$SETUP_ONLY" = 0 ]; then
  echo "This branch has no machine: checkout object/machine-1-light-yolov10s | object/machine-2-medium-yolo11s | object/machine-3-heavy-yolov8s (or --setup-only)"; exit 2; fi
[ "$SETUP_ONLY" = 1 ] || [ -n "$DET_ZIP" ] || { echo "--det-zip is required (copy it with its .zip.sha256.json)"; exit 2; }
RESULTS="$WORK/results_${MACHINE:-setup}"; mkdir -p "$RESULTS"; STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$RESULTS/run_$STAMP.log"
run_all() {
trap 'echo "FAILED (exit $?) at run_machine.sh line $LINENO - re-run the same command to resume; log: $LOG"' ERR
if [ "$PREFLIGHT" = 1 ]; then
  PF=("$HERE/preflight.py" --work-dir "$WORK")
  [ -n "$DET_ZIP" ] && PF+=(--det-zip "$DET_ZIP"); [ -n "$SEG_ZIP" ] && PF+=(--seg-zip "$SEG_ZIP"); [ -n "$KITTI" ] && PF+=(--kitti "$KITTI")
  python3 "${PF[@]}" || { echo "PREFLIGHT FAIL - fix the FAIL lines above (or --skip-preflight if you know why)"; return 2; }
fi
if [ ! -x "$WORK/.venv/bin/python" ]; then
  command -v python3.11 >/dev/null || { echo "python3.11 not found: sudo apt install python3.11 python3.11-venv (or deadsnakes / pyenv)"; return 2; }
  python3.11 -m venv "$WORK/.venv"
fi
PY="$WORK/.venv/bin/python"
if [ "$INSTALL" = 1 ]; then
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
  "$PY" -m pip install -r "$PKG/env/requirements-integration.txt"
fi
ENV_JSON="$WORK/gate_env_$STAMP.json"
"$PY" "$PKG/gates/gate_env.py" --out "$ENV_JSON" || { echo "ENV-01 failed - see $ENV_JSON and env/README.md"; return 3; }
DATASETS="$WORK/datasets"
if [ "$SETUP_ONLY" = 1 ]; then
  [ -n "$DET_ZIP" ] && "$PY" "$HERE/setup_pack.py" --zip "$DET_ZIP" --dest "$DATASETS"
  echo "SETUP DONE. Python: $PY  env report: $ENV_JSON"; return 0
fi
mapfile -t MODELS < <(python3 -c "import json;print('\n'.join(json.load(open('$PKG/protocol/machine_assignment_v1.json'))['machines']['$MACHINE']['train']))")
echo "Machine: $MACHINE -> models: ${MODELS[*]}"
DET_YAML="$("$PY" "$HERE/setup_pack.py" --zip "$DET_ZIP" --dest "$DATASETS" | tail -1)"
SEG_YAML=""
if printf '%s\n' "${MODELS[@]}" | grep -q -- '-seg$'; then
  if [ -n "$SEG_ZIP" ] && [ -f "$SEG_ZIP" ]; then SEG_YAML="$("$PY" "$HERE/setup_pack.py" --zip "$SEG_ZIP" --dest "$DATASETS" | tail -1)"
  else echo "WARNING: no --seg-zip: segmentation models skipped (SEG-01/02 stay PENDING). See dataset/BDD100K_INSSEG.md"; fi
fi
declare -A VT_ROOT VT_ZIPS=([car]="$VT_CAR_ZIP" [truck]="$VT_TRUCK_ZIP")
for h in car truck; do
  if printf '%s\n' "${MODELS[@]}" | grep -q -- "-cls-$h$"; then
    if [ -n "${VT_ZIPS[$h]}" ] && [ -f "${VT_ZIPS[$h]}" ]; then VT_ROOT[$h]="$("$PY" "$HERE/setup_pack.py" --zip "${VT_ZIPS[$h]}" --dest "$DATASETS" | tail -1)"
    else echo "WARNING: no --vt-$h-zip: $h vehicle-type classifier skipped (VTC-01 stays PENDING). See dataset/VEHICLE_TYPE.md"; fi
  fi
done
EXTRA=(--device "$DEVICE"); [ "$BATCH" -gt 0 ] && EXTRA+=(--batch "$BATCH"); [ "$WORKERS" -gt 0 ] && EXTRA+=(--workers "$WORKERS")
cd "$RESULTS"   # official pretrained weights download here; their sha256 goes into the result JSON
[ "$SMOKE" = 1 ] && "$PY" "$HERE/train_handoff.py" --model "${MODELS[0]}" --data "$DET_YAML" --pack-zip "$DET_ZIP" --out "$RESULTS" --smoke "${EXTRA[@]}"
for m in "${MODELS[@]}"; do
  if [[ "$m" == *-cls-* ]]; then
    h="${m##*-cls-}"; [ -n "${VT_ROOT[$h]:-}" ] || continue
    "$PY" "$HERE/train_vehicle_type.py" --head "$h" --data "${VT_ROOT[$h]}" --pack-zip "${VT_ZIPS[$h]}" --out "$RESULTS" --resume "${EXTRA[@]}"
  elif [[ "$m" == *-seg ]]; then
    [ -n "$SEG_YAML" ] || continue
    "$PY" "$HERE/train_handoff.py" --model "$m" --data "$SEG_YAML" --pack-zip "$SEG_ZIP" --out "$RESULTS" --resume "${EXTRA[@]}"
  else
    "$PY" "$HERE/train_handoff.py" --model "$m" --data "$DET_YAML" --pack-zip "$DET_ZIP" --out "$RESULTS" --resume "${EXTRA[@]}"
  fi
done
if [ "$BASELINE_V10N" = 1 ]; then
  "$PY" "$HERE/train_handoff.py" --model yolov10n --baseline-protocol "$PKG/baselines/yolov10n_baseline_protocol_v1.json" \
    --data "$DET_YAML" --pack-zip "$DET_ZIP" --out "$RESULTS" --resume "${EXTRA[@]}"
fi
MK=(make --machine "$MACHINE" --results "$RESULTS" --env-json "$ENV_JSON" --author "$AUTHOR")
if [ "$MACHINE" = machine_3_heavy ]; then
  if [ -n "$KITTI" ]; then
    # tracking_protocol_v2: detect yolov8s + report_split -> tracking_v2_$MACHINE (never touch tracking_$MACHINE)
    TRK="$WORK/tracking_v2_$MACHINE"
    SRC="$RESULTS/result_yolov8s_seed17.json"
    REPORT_SEQS=$("$PY" -c "import json,pathlib; p=pathlib.Path(r\"$PKG\")/\"protocol\"/\"tracking_protocol_v2.json\"; print(\" \".join(json.loads(p.read_text(encoding=\"utf-8\"))[\"evaluation\"][\"report_split\"]))")
    if [ -f "$SRC" ]; then
      [ -f "$TRK/tracking_metrics.json" ] || "$PY" "$HERE/track_tools.py" kitti-eval --result "$SRC" --kitti "$KITTI" --out "$TRK" --device "$DEVICE" --sequences $REPORT_SEQS
      for m in yolov8s yolov8s-seg; do
        [ -f "$RESULTS/result_${m}_seed17.json" ] && [ ! -f "$TRK/tracks/$m/track_frames.jsonl" ] && "$PY" "$HERE/track_tools.py" export --result "$RESULTS/result_${m}_seed17.json"           --images "$KITTI/training/image_02/0000" --sequence-id kitti_0000 --fps 10 --out "$TRK/tracks/$m/track_frames.jsonl" --device "$DEVICE"
      done
      MK+=(--tracking "$TRK" --tracks "$TRK/tracks")
    fi
  else
    echo "WARNING: no --kitti: TRK-01 / OUT-01..03 stay PENDING (KITTI Tracking is in 00_SHARED_INTEGRATION.zip -> canonical/KITTI/Tracking)"
  fi
fi

SUB="$WORK/handoff_${MACHINE}_$STAMP"
"$PY" "$HERE/submission_tools.py" "${MK[@]}" --out "$SUB"
"$PY" "$PKG/gates/gate_handoff.py" --role "$MACHINE" --submission "$SUB" --out "$SUB.gate_report.json" || true
echo "DONE. Send: $SUB (+ $SUB.gate_report.json) and the best.pt files listed in its manifest external_files."
}
# pipe (not exec > >(tee)): the last error lines always reach the terminal and the log; exit code is preserved
run_all 2>&1 | tee -a "$LOG"
exit "${PIPESTATUS[0]}"
