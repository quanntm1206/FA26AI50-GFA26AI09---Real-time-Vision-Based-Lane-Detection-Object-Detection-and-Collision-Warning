#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: train_quan_lane.sh --model ufld|laneatt --run-id ID --seed N [--resume FILE] [--execute]

Required environment:
  ADAS_PROJECT_ROOT         repository containing external/lane/<model>
  ADAS_DATA_ROOT            directory containing canonical/CULane
  ADAS_QUAN_ARTIFACT_ROOT   artifact root for Quân lane runs

Without --execute this command only prints the delegated command.
EOF
  exit 2
}

MODEL="" RUN_ID="" SEED="" RESUME="" EXECUTE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --run-id) RUN_ID="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --resume) RESUME="$2"; shift 2 ;;
    --execute) EXECUTE=1; shift ;;
    *) usage ;;
  esac
done

[[ "$MODEL" =~ ^(ufld|laneatt)$ && "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ && "$SEED" =~ ^[0-9]+$ ]] || usage
: "${ADAS_PROJECT_ROOT:?Set ADAS_PROJECT_ROOT}"
: "${ADAS_DATA_ROOT:?Set ADAS_DATA_ROOT}"
: "${ADAS_QUAN_ARTIFACT_ROOT:?Set ADAS_QUAN_ARTIFACT_ROOT}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="$SCRIPT_DIR/train_official_lane.sh"
COMMAND=(bash "$TARGET" --model "$MODEL" --run-id "$RUN_ID" --seed "$SEED")
[[ -z "$RESUME" ]] || COMMAND+=(--resume "$RESUME")
[[ "$EXECUTE" -eq 0 ]] || COMMAND+=(--execute)

printf 'Command:'
printf ' %q' "${COMMAND[@]}"
printf '\n'
if [[ "$EXECUTE" -eq 0 ]]; then
  echo "Dry run only. Add --execute after reviewing the paths and command."
  exit 0
fi
exec "${COMMAND[@]}"
