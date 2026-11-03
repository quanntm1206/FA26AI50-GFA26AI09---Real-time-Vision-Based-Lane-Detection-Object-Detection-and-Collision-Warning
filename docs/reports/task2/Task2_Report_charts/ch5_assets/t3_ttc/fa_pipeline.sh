#!/bin/bash
# carla_fa_protocol_v1 (git 05c5bbf): runtime --fcw-scale (b05b34d rule, lead source lane) on each FA episode, then score once.
CAP=/mnt/e/FA26AI71_Quan/carla_captures/capture_fa_v1
until [ -f $CAP/capture_report.json ]; do sleep 30; done
PY=~/adas_object_work/.venv/bin/python; export PYTHONUTF8=1
R=/mnt/e/wt_cursor; K=/mnt/e/wt_khang_proto; G="$K/Phân chia/Khang/adas-geodepth"
export HANDOFF_ROOT=$R PYTHONPATH="$G/src:$K/src:$K/Phân chia/Integration_Triet_Khang" HANDOFF_MODELS=~/khang_proto_v1/models_pkg10
export GEODEPTH_OUTPUTS=~/fa_v1_outputs GEODEPTH_HOOK_CONFIG=~/khang_proto_v1/hook_safegap_nomaps.yaml
mkdir -p $GEODEPTH_OUTPUTS; cd "$G"
for ep in $(ls "$CAP/frames"); do
  ls -d $GEODEPTH_OUTPUTS/*_par_${ep%.*}*_fa1 >/dev/null 2>&1 && { echo "SKIP $ep"; continue; }
  $PY scripts/run_parallel.py --images "$CAP/frames/$ep" --camera "$CAP/camera.json" --source-fps 10 --profile v22_pkg10 --tag fa1 --fcw-scale 2>&1 | tail -1
done
A=/mnt/e/FA26AI71_Quan/artifacts/t3_ttc_fcw_carla_20261016
$PY - "$CAP" "$A" <<'EOF'
import glob, json, math, os, sys
from collections import defaultdict
cap, A = sys.argv[1], sys.argv[2]
gt = defaultdict(dict)
for l in open(cap + "/frames.jsonl"):
    r = json.loads(l); gt[r["episode"]][r["frame_id"]] = r
rep = json.load(open(cap + "/capture_report.json"))
coll = {e["name"] for e in rep.get("episodes", []) if e.get("collision")}
def ttc(g):
    if g.get("gt_gap_m") is None or g.get("lead_speed_mps") is None:
        return math.inf
    c = g["gt_speed_mps"] - g["lead_speed_mps"]
    return g["gt_gap_m"] / c if c > 0.3 else math.inf
per = []; agg = defaultdict(lambda: {"episodes": 0, "frames": 0, "fa_frames": 0, "fa_onsets": 0, "hazard_frames": 0, "hazard_warned": 0})
for d in sorted(glob.glob(os.path.expanduser("~/fa_v1_outputs/*_par_*_fa1"))):
    fc = [json.loads(l) for l in open(d + "/runtime/parallel/fcw_frames.jsonl")]
    ep = fc[0]["frame_id"].rsplit("_", 1)[0]
    if ep in coll:
        per.append({"episode": ep, "excluded": "collision"}); continue
    g = gt[ep]; sc = next(iter(g.values()))["scenario"]
    a = agg[sc]; a["episodes"] += 1; a["frames"] += len(g)
    prev = False; ons = []
    for r in fc:
        x = g.get(r["frame_id"]);
        if x is None: continue
        haz = ttc(x) < 3.0
        a["hazard_frames"] += haz; a["hazard_warned"] += haz and r["warning"]
        bad = r["warning"] and not haz
        a["fa_frames"] += bad
        if bad and not prev:
            a["fa_onsets"] += 1; ons.append(r["frame_id"])
        prev = r["warning"]
    per.append({"episode": ep, "scenario": sc, "fused": len(fc), "frames": len(g), "fa_onsets": ons})
tot = {k: sum(v[k] for v in agg.values()) for k in ("episodes", "frames", "fa_frames", "fa_onsets", "hazard_frames", "hazard_warned")}
for v in list(agg.values()) + [tot]:
    m = v["frames"] * 0.1 / 60; v["minutes"] = round(m, 2)
    v["fa_onsets_per_min"] = v["fa_onsets"] / m if m else None; v["fa_frames_per_min"] = v["fa_frames"] / m if m else None
res = {"schema": "fcw-fa-heldout-v1", "protocol": "carla_fa_protocol_v1.json (git 05c5bbf)", "rule": "E4/3.5 s/2, lead source lane (runtime b05b34d)",
       "fa_definition": "warning frame with GT in-path TTC >= 3 s or no in-path vehicle; onset = rising edge", "by_scenario": agg, "total": tot, "per_episode": per}
print(json.dumps({"by_scenario": agg, "total": tot}, indent=1))
json.dump(res, open(A + "/fa_heldout_v1.json", "w"), indent=1)
EOF
echo FA_PIPELINE_DONE
