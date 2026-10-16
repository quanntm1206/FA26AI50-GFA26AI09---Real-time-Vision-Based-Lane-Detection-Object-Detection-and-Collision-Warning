#!/bin/bash
# pc_procs_protocol_v1.json: ABAB baseline vs S1+worker-processes on the PC (PROVISIONAL), with machine-state logs.
PY=~/adas_exp/.venv/bin/python; export PYTHONUTF8=1
R="/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"
K=/mnt/e/wt_khang_proto; G="$K/Phân chia/Khang/adas-geodepth"
export HANDOFF_ROOT="$R" PYTHONPATH="$G/src:$K/src:$K/Phân chia/Integration_Triet_Khang" HANDOFF_MODELS=~/khang_proto_v1/models_pkg10
export GEODEPTH_OUTPUTS=~/pc_procs_outputs GEODEPTH_HOOK_CONFIG=~/khang_proto_v1/hook_safegap_nomaps.yaml
CLIP=/mnt/e/A73_raw/drive_20261004/raw/Movies/LaneTeach/LaneTeach_20261004_084053.mp4
CAM="$K/Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/a73/20261004_084053.json"
ENG=~/adas_object_work/engines/yolov8s_v1.engine; MENG=~/adas_object_work/engines/seg_ft960/best.engine
LOG=/mnt/e/FA26AI71_Quan/artifacts/int01_final_rtx4060_20261016/pc_procs_abab.log
mkdir -p $GEODEPTH_OUTPUTS; cd "$G"
st() { echo "gpu[$(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,pstate,utilization.gpu --format=csv,noheader)] cpu_mhz=$(awk '/MHz/{s+=$4;n++}END{printf "%.0f", s/n}' /proc/cpuinfo)"; }
for pair in 1 2 3; do
  for arm in A B; do
    tag=pcab2_${arm}_r$pair
    ls -d $GEODEPTH_OUTPUTS/*_$tag >/dev/null 2>&1 && { echo "SKIP $tag" >> $LOG; continue; }
    extra=""; [ $arm = B ] && extra="--gmc-prefetch --worker-processes"
    echo "[$(date +%T)] run $tag $extra | before $(st)" >> $LOG
    $PY scripts/run_parallel.py --video "$CLIP" --camera "$CAM" --source-fps 30 --profile v22_pkg10 --tag $tag --max-frames 1800 \
        --det-engine $ENG --mask-engine $MENG $extra 2>&1 | tail -1 >> $LOG
    echo "[$(date +%T)] end $tag | after $(st)" >> $LOG
    sleep 20
  done
done
$PY - <<'EOF' >> $LOG
import glob, json, os
o = os.path.expanduser("~/pc_procs_outputs"); rows = []
for d in sorted(glob.glob(f"{o}/*_pcab2_*")):
    x = json.load(open(d + "/runtime/parallel/report.json"))["runs"]["parallel"]
    rows.append({"run": d.rsplit("_pcab2_", 1)[1], "fps": x["throughput_fps"], "dropped": x["dropped_frames"], "offered": x["offered_frames"],
                 "e2e_p95": x["e2e_ms_from_capture"]["p95"], "object_p50": x["per_model_infer_ms"]["object"]["p50"]})
json.dump(rows, open("/mnt/e/FA26AI71_Quan/artifacts/int01_final_rtx4060_20261016/pc_procs_abab_v2.json", "w"), indent=1)
print(json.dumps(rows, indent=1))
EOF
echo ABAB_DONE >> $LOG
