#!/bin/bash
# O1 (protocol docs/reports/week/object_week_protocol_v1.json): INT-01 config D on the PC with S1 (--gmc-prefetch) + --worker-processes.
# 1) output parity: queue-all (--source-fps 0), 300 frames, arm A flags vs arm B flags, both with the TRT engines;
# 2) 1 warm-up run (arm B, discarded, declared before) then A,B,A,B,A,B at --source-fps 30, 1800 frames, 20 s pause, machine state logged;
# 3) o1_gate.py scores every run with the official gates.checks int_01 + int_02.
# Same inputs as pc_procs_protocol_v1 (2026-10-16); runtime = this worktree (HANDOFF_ROOT), geodepth = /mnt/e/wt_khang_proto 46034a1.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WT="$(cd "$HERE/../.." && pwd)"
PY=~/adas_exp/.venv/bin/python; export PYTHONUTF8=1 YOLO_AUTOINSTALL=false
K=/mnt/e/wt_khang_proto; G="$K/Phân chia/Khang/adas-geodepth"
# HEAD comes from Windows git (KHANG_PROTO_HEAD): WSL git cannot read a worktree whose .git points to a Windows path (O1 fail 2026-11-13 08:46); run tags wk2_* after the 13/11 19:39 attempt failed (module khang not on PYTHONPATH)
[ "${KHANG_PROTO_HEAD:-$(git -C "$K" rev-parse --short HEAD 2>/dev/null)}" = 46034a1 ] || { echo "wt_khang_proto is not at 46034a1 (KHANG_PROTO_HEAD=${KHANG_PROTO_HEAD:-unset})"; exit 2; }
export HANDOFF_ROOT="$WT" PYTHONPATH="$G/src:$K/src:$WT/Phân chia/Integration_Triet_Khang:$K/Phân chia/Integration_Triet_Khang" HANDOFF_MODELS=~/khang_proto_v1/models_pkg10
export GEODEPTH_OUTPUTS=~/week_o1_outputs GEODEPTH_HOOK_CONFIG=~/khang_proto_v1/hook_safegap_nomaps.yaml
CLIP=/mnt/e/A73_raw/drive_20261004/raw/Movies/LaneTeach/LaneTeach_20261004_084053.mp4
CAM="$WT/Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/a73/20261004_084053.json"
ENG=~/adas_object_work/engines/yolov8s_v1.engine; MENG=~/adas_object_work/engines/seg_ft960/best.engine
OUT=/mnt/d/FA26AI71_d4/week/O1; mkdir -p "$OUT" "$GEODEPTH_OUTPUTS"; LOG=$OUT/o1_runs.log
[ "$(df -BG --output=avail /mnt/e | tail -1 | tr -dc 0-9)" -ge 2 ] || { echo "STOP: E: < 2 GB free"; exit 3; }
$PY -c "import onnxruntime as o,sys; p=o.get_available_providers(); print(p); sys.exit(0 if 'CUDAExecutionProvider' in p else 4)" || exit 4
sha256sum "$ENG" "$MENG" | tee "$OUT/engines.sha256"
cd "$G"
st() { echo "gpu[$(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,pstate,utilization.gpu,memory.used --format=csv,noheader)] cpu_mhz=$(awk '/MHz/{s+=$4;n++}END{printf "%.0f", s/n}' /proc/cpuinfo) load=$(cut -d' ' -f1 /proc/loadavg)"; }
run() {  # tag fps frames extra...
  local tag=$1 fps=$2 n=$3; shift 3
  ls -d "$GEODEPTH_OUTPUTS"/*_"$tag" >/dev/null 2>&1 && { echo "SKIP $tag" | tee -a "$LOG"; return 0; }
  echo "[$(date +%T)] run $tag $* | before $(st)" | tee -a "$LOG"
  $PY scripts/run_parallel.py --video "$CLIP" --camera "$CAM" --source-fps "$fps" --profile v22_pkg10 --tag "$tag" --max-frames "$n" \
      --det-engine "$ENG" --mask-engine "$MENG" "$@" > "$OUT/run_$tag.log" 2>&1; echo "exit $? $tag (full log $OUT/run_$tag.log)" | tee -a "$LOG"; tail -3 "$OUT/run_$tag.log"
  echo "[$(date +%T)] end $tag | after $(st)" | tee -a "$LOG"
}
B="--gmc-prefetch --worker-processes"
run wk2_eq_A 0 300
run wk2_eq_B 0 300 $B
ls "$GEODEPTH_OUTPUTS"/*_wk2_eq_B/runtime/parallel/report.json >/dev/null 2>&1 || { echo "STOP: equivalence run failed, see runtime.log"; tail -5 "$(ls -d "$GEODEPTH_OUTPUTS"/*_wk2_eq_B | tail -1)"/runtime.log; exit 5; }
sleep 20
run wk2_warm_B 30 1800 $B; sleep 20
for pair in 1 2 3; do
  run wk2_A_r$pair 30 1800; sleep 20
  run wk2_B_r$pair 30 1800 $B; sleep 20
done
$PY "$HERE/o1_gate.py" --outputs "$GEODEPTH_OUTPUTS" --out "$OUT/o1_result.json" --score-only
