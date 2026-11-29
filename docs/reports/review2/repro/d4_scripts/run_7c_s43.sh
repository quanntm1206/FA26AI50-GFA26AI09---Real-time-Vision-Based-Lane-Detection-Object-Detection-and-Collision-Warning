#!/bin/bash
# D4-7c seed-43 jobs on this PC (pre-registration addendum 2): batch 16 as recipe, workers 6 (8 got the final val RAM-killed).
export JOBS="d4_7c_foldA_s43_maskon d4_7c_foldB_s43_maskon"
export WORKERS=${WORKERS:-6}
bash /mnt/d/FA26AI71_d4/taskC/run_7c_local.sh
