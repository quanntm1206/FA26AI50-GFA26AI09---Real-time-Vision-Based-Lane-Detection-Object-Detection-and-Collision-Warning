#!/usr/bin/env bash
# machine_1_light -> yolov10 (n then s). Usage: ./run.sh <dataset_zip> [dest] [device] [batch]
exec "$(dirname "$0")/../common/run_machine.sh" machine_1_light "$@"
