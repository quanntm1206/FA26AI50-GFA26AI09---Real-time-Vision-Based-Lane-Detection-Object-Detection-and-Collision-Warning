#!/bin/bash
# Review round 3 A3: all 51 FCW v2 (held-out) episodes through the real-time runtime with --fcw-scale (source-fps 10, frames dropped when busy).
# Score warnings from runtime fcw_frames.jsonl with the same event definition as warn_rule_grid.score (report-only; rule unchanged).
PY=~/adas_object_work/.venv/bin/python; export PYTHONUTF8=1
R=/mnt/e/wt_cursor; K=/mnt/e/wt_khang_proto; G="$K/Phân chia/Khang/adas-geodepth"
export HANDOFF_ROOT=$R PYTHONPATH="$G/src:$K/src:$K/Phân chia/Integration_Triet_Khang" HANDOFF_MODELS=~/khang_proto_v1/models_pkg10
export GEODEPTH_OUTPUTS=~/fcwrt51_outputs GEODEPTH_HOOK_CONFIG=~/khang_proto_v1/hook_safegap_nomaps.yaml
CAP=/mnt/e/FA26AI71_Quan/carla_captures/capture_fcw_v2
mkdir -p $GEODEPTH_OUTPUTS; cd "$G"
for ep in $(ls "$CAP/frames"); do
  ls -d $GEODEPTH_OUTPUTS/*_par_${ep%.*}*_fcwrt51 >/dev/null 2>&1 && { echo "SKIP $ep"; continue; }
  $PY scripts/run_parallel.py --images "$CAP/frames/$ep" --camera "$CAP/camera.json" --source-fps 10 --profile v22_pkg10 --tag fcwrt51 --fcw-scale 2>&1 | tail -1
done
A=/mnt/e/FA26AI71_Quan/artifacts/t3_ttc_fcw_carla_20261016
$PY - "$A" "$CAP" <<'EOF'
import glob, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, sys.argv[1])
from score_ttc import jl, gt_ttc, WARM_S
gt = defaultdict(list)
for r in jl(sys.argv[2] + "/frames.jsonl"):
    gt[r["episode"]].append(r)
o = os.path.expanduser("~/fcwrt51_outputs"); per = []
for d in sorted(glob.glob(f"{o}/*_par_*_fcwrt51")):
    fc = {r["frame_id"]: r for r in jl(f"{d}/runtime/parallel/fcw_frames.jsonl")}
    ep = next(iter(fc)).rsplit("_", 1)[0]
    g = [x for x in sorted(gt[ep], key=lambda r: r["t_s"]) if x["t_s"] >= WARM_S]
    e = [{"gt_ttc": gt_ttc(x), "warn": bool((fc.get(x["frame_id"]) or {}).get("warning")), "fused": x["frame_id"] in fc} for x in g]
    i = next((j for j, x in enumerate(e) if x["gt_ttc"] < 3.0), None)
    if i is None:
        continue
    j = next((k for k in range(max(0, i - 30), len(e)) if e[k]["warn"]), None)
    last15 = e[max(0, len(e) - 15):]
    per.append({"episode": ep, "gt_ttc_at_first_warning": e[j]["gt_ttc"] if j is not None else None,
                "frames": len(e), "dropped": sum(not x["fused"] for x in e), "dropped_last_1.5s": sum(not x["fused"] for x in last15)})
v = np.array([p["gt_ttc_at_first_warning"] if p["gt_ttc_at_first_warning"] is not None else -1.0 for p in per])
res = {"schema": "fcw-runtime51-v1", "rule": "E4 Kalman ln(h), TTC<3.5 s, debounce 2 (runtime --fcw-scale, real dt)", "events": len(per),
       "warned": int((v >= 0).sum()), "warned_ge_2.0s": int((v >= 2).sum()), "warned_ge_1.5s": int((v >= 1.5).sum()),
       "median_gt_ttc_at_warning_s": float(np.median(v[v >= 0])) if (v >= 0).any() else None,
       "dropped_frames_total": sum(p["dropped"] for p in per), "frames_total": sum(p["frames"] for p in per),
       "episodes_with_drop_in_last_1.5s": sum(p["dropped_last_1.5s"] > 0 for p in per), "per_episode": per}
print(json.dumps({k: v for k, v in res.items() if k != "per_episode"}, indent=1))
json.dump(res, open(sys.argv[1] + "/fcw_runtime51_v1.json", "w"), indent=1)
EOF
echo FCWRT51_DONE
