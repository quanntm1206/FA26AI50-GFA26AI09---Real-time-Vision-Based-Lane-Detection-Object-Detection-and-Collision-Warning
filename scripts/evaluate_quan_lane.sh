#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: evaluate_quan_lane.sh --model ufld|laneatt --checkpoint FILE --run-id ID [--execute]

Required environment:
  ADAS_PROJECT_ROOT         repository containing external/lane/<model>
  ADAS_DATA_ROOT            directory containing canonical/CULane
  ADAS_QUAN_ARTIFACT_ROOT   artifact root for Quân lane runs

Without --execute this command only prints the evaluator command.
EOF
  exit 2
}

MODEL="" CHECKPOINT="" RUN_ID="" EXECUTE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --run-id) RUN_ID="$2"; shift 2 ;;
    --execute) EXECUTE=1; shift ;;
    *) usage ;;
  esac
done

[[ "$MODEL" =~ ^(ufld|laneatt)$ && "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ && -n "$CHECKPOINT" ]] || usage
: "${ADAS_PROJECT_ROOT:?Set ADAS_PROJECT_ROOT}"
: "${ADAS_DATA_ROOT:?Set ADAS_DATA_ROOT}"
: "${ADAS_QUAN_ARTIFACT_ROOT:?Set ADAS_QUAN_ARTIFACT_ROOT}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="$ADAS_QUAN_ARTIFACT_ROOT/experiments/$RUN_ID/evaluations/final"
COMMAND=(
  bash "$SCRIPT_DIR/run_official_lane.sh"
  --model "$MODEL"
  --repo "$ADAS_PROJECT_ROOT/external/lane/$MODEL"
  --checkpoint "$CHECKPOINT"
  --data-root "$ADAS_DATA_ROOT/canonical/CULane"
  --output-dir "$OUTPUT_DIR"
)

printf 'Command:'
printf ' %q' "${COMMAND[@]}"
printf '\n'
if [[ "$EXECUTE" -eq 0 ]]; then
  echo "Dry run only. Add --execute after confirming the frozen checkpoint."
  exit 0
fi
exec "${COMMAND[@]}"
