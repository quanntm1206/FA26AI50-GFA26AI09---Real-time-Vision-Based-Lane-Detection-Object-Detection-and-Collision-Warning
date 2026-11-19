#!/usr/bin/env bash
# machine_2_medium -> yolo11 (n then s). Usage: ./run.sh <dataset_zip> [dest] [device] [batch]
exec "$(dirname "$0")/../common/run_machine.sh" machine_2_medium "$@"
