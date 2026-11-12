#!/usr/bin/env bash
# Load-test ladder (see run_loadtest.py for options). Needs the stack up and `pip install -r requirements-load.txt`.
#   loadtest/run_loadtest.sh [--users 1,5,10 --duration 30 --host http://localhost:8080]
# PYTHON=<interpreter> to choose the venv python; DATA_DIR / LOAD_DATA_DIR = KITTI root.
set -euo pipefail
exec "${PYTHON:-python}" "$(dirname "$0")/run_loadtest.py" "$@"
