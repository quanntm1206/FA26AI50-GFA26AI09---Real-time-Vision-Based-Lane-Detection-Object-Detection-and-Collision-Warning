#!/bin/bash
# --worker-processes equivalence on real models (PC, WSL): A73 clip, 300 frames, --source-fps 0 (queue everything), thread vs process mode.
PY=~/adas_object_work/.venv/bin/python; export PYTHONUTF8=1
R=/mnt/e/wt_cursor; K=/mnt/e/wt_khang_proto; G="$K/Phân chia/Khang/adas-geodepth"
export HANDOFF_ROOT=$R PYTHONPATH="$G/src:$K/src:$K/Phân chia/Integration_Triet_Khang" HANDOFF_MODELS=~/khang_proto_v1/models_pkg10
export GEODEPTH_OUTPUTS=~/procs_eq_outputs GEODEPTH_HOOK_CONFIG=~/khang_proto_v1/hook_safegap_nomaps.yaml
CLIP=/mnt/e/A73_raw/drive_20261004/raw/Movies/LaneTeach/LaneTeach_20261004_084053.mp4
CAM="$K/Phân chia/Integration_Triet_Khang/quan_provides/camera_profiles/a73/20261004_084053.json"
mkdir -p $GEODEPTH_OUTPUTS; cd "$G"
for mode in thread procs; do
  ls -d $GEODEPTH_OUTPUTS/*_eq2_$mode >/dev/null 2>&1 && { echo "SKIP $mode"; continue; }
  extra=""; [ $mode = procs ] && extra="--worker-processes"
  echo "RUN $mode $(date +%T)"
  $PY scripts/run_parallel.py --video "$CLIP" --camera "$CAM" --source-fps 0 --profile v22_pkg10 --tag eq2_$mode --max-frames 300 $extra 2>&1 | tail -2
done
$PY - <<'EOF'
import glob, json, os
o = os.path.expanduser("~/procs_eq_outputs")
def load(mode, stem):
    d = sorted(glob.glob(f"{o}/*_eq2_{mode}"))[-1]
    p = f"{d}/runtime/parallel/{stem}.jsonl"
    return [json.loads(l) for l in open(p)], d
res = {}
for stem, key in (("track_frames", "detections"), ("lane_frames", "lanes")):
    a, da = load("thread", stem); b, db = load("procs", stem)
    ia = {r["frame_id"]: r for r in a}; ib = {r["frame_id"]: r for r in b}
    common = sorted(set(ia) & set(ib))
    def sig(r):
        if stem == "track_frames":
            return [(d.get("track_id"), d.get("label"), [round(v, 2) for v in d["bbox_xyxy_px"]]) for d in r.get("detections", [])]
        return json.dumps(r.get("lanes") or r.get("lane") or r.get("boundaries"), sort_keys=True, default=str)[:2000]
    diff = [f for f in common if sig(ia[f]) != sig(ib[f])]
    res[stem] = {"thread": len(a), "procs": len(b), "common": len(common), "differ": len(diff), "first_diff": diff[:3]}
rep = {m: json.load(open(sorted(glob.glob(f"{o}/*_eq2_{m}"))[-1] + "/runtime/parallel/report.json"))["runs"]["parallel"] for m in ("thread", "procs")}
res["throughput_fps_queue_all"] = {m: rep[m]["throughput_fps"] for m in rep}
print(json.dumps(res, indent=1))
json.dump(res, open("/mnt/e/FA26AI71_Quan/artifacts/int01_final_rtx4060_20261016/procs_eq_check_v1.json", "w"), indent=1)
EOF
echo EQ_DONE
