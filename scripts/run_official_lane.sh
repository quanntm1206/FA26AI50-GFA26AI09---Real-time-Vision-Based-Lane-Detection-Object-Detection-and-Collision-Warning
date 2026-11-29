#!/usr/bin/env bash
set -eo pipefail

usage() {
  echo "Usage: $0 --model ufld|laneatt|resa|clrnet --repo PATH --checkpoint FILE --data-root CULANE --output-dir DIR" >&2
  exit 2
}

MODEL="" REPO="" CHECKPOINT="" DATA_ROOT="" OUTPUT_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    *) usage ;;
  esac
done

[[ "$MODEL" =~ ^(ufld|laneatt|resa|clrnet)$ ]] || usage
[[ -d "$REPO" && -f "$CHECKPOINT" && -f "$DATA_ROOT/list/test.txt" ]] || usage
mkdir -p "$OUTPUT_DIR"

case "$MODEL" in
  ufld)
    # Upstream builds the native evaluator command with os.system and does not
    # quote paths. Route only evaluator-facing paths through ASCII/no-space
    # symlinks while preserving the real artifact and dataset locations.
    SAFE_ROOT="$(mktemp -d /tmp/adas-culane-eval.XXXXXX)"
    trap 'rm -rf -- "$SAFE_ROOT"' EXIT
    mkdir -p "$OUTPUT_DIR/predictions"
    ln -s "$DATA_ROOT" "$SAFE_ROOT/data"
    ln -s "$OUTPUT_DIR/predictions" "$SAFE_ROOT/output"
    cd "$REPO"
    python test.py configs/culane.py \
      --data_root "$SAFE_ROOT/data" --test_model "$CHECKPOINT" \
      --test_work_dir "$SAFE_ROOT/output"
    ;;
  laneatt)
    cd "$REPO"
    EXP_NAME="adas_culane_r18"
    EXP_DIR="$REPO/experiments/$EXP_NAME"
    mkdir -p "$EXP_DIR/models" "$EXP_DIR/results"
    python - "$CHECKPOINT" "$DATA_ROOT" "$EXP_DIR/config.yaml" <<'PY'
import sys, yaml
from pathlib import Path
checkpoint, data_root, output = map(Path, sys.argv[1:])
source = checkpoint.parent.parent / 'config.yaml'
cfg = yaml.load(source.read_text(encoding='utf-8'), Loader=yaml.FullLoader)
for split in ('train', 'val', 'test'):
    cfg['datasets'][split]['parameters']['root'] = str(data_root)
output.write_text(yaml.dump(cfg, sort_keys=False), encoding='utf-8')
PY
    ln -sfn "$CHECKPOINT" "$EXP_DIR/models/model_0015.pt"
    PYTHONPATH="$REPO/lib/nms/src${PYTHONPATH:+:$PYTHONPATH}" \
      python main.py test --exp_name "$EXP_NAME" --epoch 15
    cp -a "$EXP_DIR/results/epoch_0015/." "$OUTPUT_DIR/"
    ;;
  resa)
    [[ -L "$REPO/data/CULane" && "$(readlink -f "$REPO/data/CULane")" == "$(readlink -f "$DATA_ROOT")" ]] || {
      echo "ERROR: run link_lane_datasets.sh before RESA evaluation" >&2
      exit 1
    }
    cd "$REPO"
    python main.py configs/culane.py --validate --load_from "$CHECKPOINT" --gpus 0 --work_dirs "$OUTPUT_DIR"
    ;;
  clrnet)
    [[ -L "$REPO/data/CULane" && "$(readlink -f "$REPO/data/CULane")" == "$(readlink -f "$DATA_ROOT")" ]] || {
      echo "ERROR: run link_lane_datasets.sh before CLRNet evaluation" >&2
      exit 1
    }
    cd "$REPO"
    python main.py configs/clrnet/clr_resnet18_culane.py --validate \
      --load_from "$CHECKPOINT" --gpus 0 --work_dirs "$OUTPUT_DIR"
    ;;
esac
