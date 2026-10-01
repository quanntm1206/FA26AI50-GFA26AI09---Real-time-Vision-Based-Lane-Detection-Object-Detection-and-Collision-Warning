#!/usr/bin/env bash
# machine_3_heavy -> yolov8 (n then s). Usage: ./run.sh <dataset_zip> [dest] [device] [batch]
exec "$(dirname "$0")/../common/run_machine.sh" machine_3_heavy "$@"
