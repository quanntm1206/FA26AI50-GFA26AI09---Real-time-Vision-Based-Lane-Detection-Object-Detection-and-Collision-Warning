#!/usr/bin/env bash
# Generic machine runner (Linux/WSL). Usage: common/run_machine.sh <machine_1_light|machine_2_medium|machine_3_heavy> <dataset_zip> [dest] [device] [batch]
set -euo pipefail
MACHINE="$1"; ZIP="$2"; DEST="${3:-$(dirname "$0")/../_dataset}"; DEVICE="${4:-0}"; BATCH="${5:-0}"
COMMON="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(dirname "$COMMON")"
OUT="$ROOT/results_$MACHINE"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run_$(date +%Y%m%d_%H%M%S).log") 2>&1
[ -x "$ROOT/.venv/bin/python" ] || python3 -m venv "$ROOT/.venv"
PY="$ROOT/.venv/bin/python"
"$PY" -m pip install --upgrade pip
"$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || \
  "$PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install -r "$COMMON/requirements.txt"
"$PY" "$COMMON/setup_dataset.py" --zip "$ZIP" --dest "$DEST"
DATA="$(cd "$DEST" && pwd)/bdd100k_det_yolo/data.yaml"
mapfile -t WEIGHTS < <("$PY" -c "import json,sys;print('\n'.join(json.load(open('$COMMON/protocol.json',encoding='utf-8'))['machines']['$MACHINE']['weights']))")
EXTRA=(--device "$DEVICE"); [ "$BATCH" -gt 0 ] && EXTRA+=(--batch "$BATCH")
cd "$OUT"
"$PY" "$COMMON/train_one.py" --weights "${WEIGHTS[0]}" --data "$DATA" --out "$OUT" --smoke "${EXTRA[@]}"
for w in "${WEIGHTS[@]}"; do
  "$PY" "$COMMON/train_one.py" --weights "$w" --data "$DATA" --out "$OUT" --resume "${EXTRA[@]}"
done
echo "DONE. Send back: $OUT"
