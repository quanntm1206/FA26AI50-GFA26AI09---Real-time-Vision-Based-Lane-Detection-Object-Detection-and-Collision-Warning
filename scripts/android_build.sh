#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ $# -eq 0 ]]; then
  set -- testDebugUnitTest assembleDebug
fi

cd "$REPO_ROOT/android"
./gradlew --no-daemon "$@"
