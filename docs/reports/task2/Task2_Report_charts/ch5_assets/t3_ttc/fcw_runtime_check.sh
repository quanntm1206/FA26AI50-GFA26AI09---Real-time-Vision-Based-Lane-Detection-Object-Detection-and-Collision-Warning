#!/bin/bash
# --fcw-scale runtime equivalence: runtime fcw_frames.jsonl vs offline ttc_v2.episode() E4 + rule (3.5 s, debounce 2) replayed on the SAME run outputs.
# 8 FCW v2 episodes (CCRs/CCRm/CCRb mix), source-fps 10 like the scored runs. Research check, report-only.
PY=~/adas_object_work/.venv/bin/python; export PYTHONUTF8=1
R=/mnt/e/wt_cursor; K=/mnt/e/wt_khang_proto; G="$K/Phân chia/Khang/adas-geodepth"
export HANDOFF_ROOT=$R PYTHONPATH="$G/src:$K/src:$K/Phân chia/Integration_Triet_Khang" HANDOFF_MODELS=~/khang_proto_v1/models_pkg10
export GEODEPTH_OUTPUTS=~/fcwrt_outputs GEODEPTH_HOOK_CONFIG=~/khang_proto_v1/hook_safegap_nomaps.yaml
CAP=/mnt/e/FA26AI71_Quan/carla_captures/capture_fcw_v2
mkdir -p $GEODEPTH_OUTPUTS; cd "$G"
EPS=$(ls "$CAP/frames" | awk 'NR%6==1' | head -8)
for ep in $EPS; do
  ls -d $GEODEPTH_OUTPUTS/*_par_${ep%.*}*_fcwrt >/dev/null 2>&1 && { echo "SKIP $ep"; continue; }
  echo "RUN $ep $(date +%T)"
  $PY scripts/run_parallel.py --images "$CAP/frames/$ep" --camera "$CAP/camera.json" --source-fps 10 --profile v22_pkg10 --tag fcwrt --fcw-scale 2>&1 | tail -1
done
A=/mnt/e/FA26AI71_Quan/artifacts/t3_ttc_fcw_carla_20261016
$PY - "$A" "$CAP" <<'EOF'
import glob, json, os, sys
from collections import defaultdict
sys.path.insert(0, sys.argv[1])
import ttc_v2
from score_ttc import jl
ttc_v2.THR, ttc_v2.DEB = 3.5, 2
gt = defaultdict(list)
for r in jl(sys.argv[2] + "/frames.jsonl"):
    gt[r["episode"]].append(r)
o = os.path.expanduser("~/fcwrt_outputs"); res = {"episodes": []}
for d in sorted(glob.glob(f"{o}/*_par_*_fcwrt")):
    rr = jl(f"{d}/hook/track_range_risk.jsonl") if os.path.exists(f"{d}/hook/track_range_risk.jsonl") else jl(f"{d}/runtime/parallel/track_range_risk.jsonl")
    tf = jl(f"{d}/runtime/parallel/track_frames.jsonl")
    fc = {r["frame_id"]: r for r in jl(f"{d}/runtime/parallel/fcw_frames.jsonl")}
    ep = tf[0]["frame_id"].rsplit("_", 1)[0]
    g = sorted(gt[ep], key=lambda r: r["t_s"])
    # replay reference over frames the runtime fused (dropped frames have no rows in either)
    fused = set(fc)
    ref_rows = [x for x in g if x["frame_id"] in fused]
    ref = ttc_v2.episode([dict(x, t_s=99) for x in ref_rows], rr, tf)   # t_s=99 -> keep every frame (no warm-up cut)
    n = dt = dw = 0; first = []
    for x, gr in zip(ref, ref_rows):
        f = fc[gr["frame_id"]]; n += 1
        a, b = x["ttc"]["E4_kalman_logh_cv"], f.get("ttc_scale_s")
        if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-6):
            dt += 1; first.append((gr["frame_id"], a, b)) if len(first) < 3 else None
        if bool(x["warn"]["E4_kalman_logh_cv"]) != bool(f.get("warning")):
            dw += 1
    res["episodes"].append({"episode": ep, "fused_frames": n, "gt_frames": len(g), "ttc_differ": dt, "warn_differ": dw, "first_diff": first,
                            "runtime_warn_frames": sum(1 for f in fc.values() if f.get("warning"))})
assert res["episodes"], "no runs found"
res["all_equal"] = all(e["ttc_differ"] == 0 and e["warn_differ"] == 0 for e in res["episodes"])
print(json.dumps(res, indent=1, default=str))
json.dump(res, open(sys.argv[1] + "/fcw_runtime_check_v1.json", "w"), indent=1, default=str)
EOF
echo FCWRT_DONE
