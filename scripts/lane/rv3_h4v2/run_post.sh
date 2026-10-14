#!/usr/bin/env bash
# H4 v2 post-capture stages (adapted from du_town13x_oneshot_20261003/run_post.sh).
# Stages: label | gt | infer | marking | crossing | decision
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
E=E:/FA26AI71_Quan/artifacts/lane/intrusion_next
B=/e/FA26AI71_Quan/artifacts/lane/intrusion_next
S=$B/ec_rv3_h4v2_town06_run
P=$B/ch_near_wheel_pipeline_20261002
R4=$B/di_round4_20261002
PROBE=${PROBE:-$HERE/route_probe_town06_v2.json}
export PYTHONPATH=E:/FA26AI71_Quan/envs/carla_eval_py312
ROADS=$(python -c "import json;d=json.load(open(r'$PROBE',encoding='utf-8'));print(' '.join(str(r['road_id']) for r in d.get('chosen') or d.get('picked') or []))")
TAGS=""
for w in ClearNoon WetCloudySunset; do for r in $ROADS; do TAGS="$TAGS ${w}_r${r}"; done; done
case "${1:-}" in
label)
  cd "$P" || exit 1
  for t in $TAGS; do
    w=${t%_r*}; r=${t#*_r}
    CH_PROTOCOL=protocol_ch_v15r${r}_$w.json python -X utf8 label_ch_v6.py \
      --capture "E:/lane_rv2_v3/test_town06_$t" --name "test_town06_${t}_v6" 2>&1 | tail -1
    python -X utf8 oracle_audit_ch.py --capture "E:/lane_rv2_v3/test_town06_$t" --labels "test_town06_${t}_v6" >/dev/null 2>&1 || true
  done;;
gt)
  mkdir -p "$S"
  for t in $TAGS; do
    w=${t%_r*}; r=${t#*_r}
    python "$HERE/gt_marking_h4v2.py" --capture "E:/lane_rv2_v3/test_town06_$t" \
      --protocol "$E/ch_near_wheel_pipeline_20261002/protocol_ch_v15r${r}_$w.json" --split test \
      --labels "$E/ch_near_wheel_pipeline_20261002/labels_test_town06_${t}_v6.json" \
      --out "$E/ec_rv3_h4v2_town06_run/gt5_town06_$t.json" | tail -1
  done;;
infer)
  MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-E -- bash /mnt/e/FA26AI71_Quan/lane_worktree/scripts/lane/rv3_h4v2/infer_h4v2_wsl.sh;;
marking)
  cd "$B/dl_marking_v5_20261003" || exit 1
  PAIRS=""
  for t in $TAGS; do
    python -X utf8 marking_v5.py sample --raw "$S/ft_clrnet/town06_$t/raw_lanes.jsonl" \
      --capture "E:/lane_rv2_v3/test_town06_$t" \
      --labels-episodes "$P/labels_test_town06_${t}_v6.json" --out "$S/s5_town06_$t.npz" | tail -1
    python -X utf8 marking_v5.py sample --strip S1 --half 0.75 --raw "$S/ft_clrnet/town06_$t/raw_lanes.jsonl" \
      --capture "E:/lane_rv2_v3/test_town06_$t" \
      --labels-episodes "$P/labels_test_town06_${t}_v6.json" --out "$S/s6_town06_$t.npz" | tail -1
    PAIRS="$PAIRS $t=$E/ec_rv3_h4v2_town06_run/s5_town06_$t.npz=$E/ec_rv3_h4v2_town06_run/s6_town06_$t.npz=$E/ec_rv3_h4v2_town06_run/gt5_town06_$t.json"
  done
  cd "$B/do_marking_v6_20261003" || exit 1
  python -X utf8 c12.py evaluate --selection "$E/do_marking_v6_20261003/marking_v6_selection_v6.json" \
    --out "$E/ec_rv3_h4v2_town06_run/town06_marking_v6_metrics.json" --pairs $PAIRS;;
crossing)
  mkdir -p "$S/merged/town06"
  python -X utf8 - <<PY
import json, os
P = r"$P/"
tags = """$TAGS""".split()
eps = []
for t in tags:
    lab = P + f"labels_test_town06_{t}_v6.json"
    if not os.path.exists(lab):
        continue
    for e in json.load(open(lab))["episodes"]:
        if e.get("status", "captured") != "captured":
            continue
        e = dict(e); e["episode_id"] = f"{t}::{e['episode_id']}"; eps.append(e)
json.dump({"schema": "quan-labels-merged-v1", "episodes": eps}, open(r"$S/labels_town06_eval.json", "w"))
with open(r"$S/merged/town06/raw_lanes.jsonl", "w", encoding="utf-8") as o:
    for t in tags:
        path = rf"$S/ft_clrnet/town06_{t}/raw_lanes.jsonl"
        if not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8"):
            r = json.loads(line); r["episode_id"] = f"{t}::{r['episode_id']}"; o.write(json.dumps(r) + "\n")
print(len(eps), "episodes")
PY
  python -X utf8 "$R4/arms_score_r4.py" evaluate --profile "$R4/profile_FT1r4_frozen_v1.json" \
    --input "$S/merged/town06/raw_lanes.jsonl" --labels "$S/labels_town06_eval.json" \
    --out "$S/town06_metrics_FT1r4_v1.json" >/dev/null
  python -X utf8 "$R4/arms_score_r4.py" ci --metrics "$S/town06_metrics_FT1r4_v1.json" --out "$S/town06_ci_v1.json";;
decision)
  python "$HERE/eval_h4v2.py" --probe "$PROBE" \
    --label-metrics "${LABEL_METRICS:-$S/label_metrics_h4v2.json}" \
    --marking-metrics "${MARKING_METRICS:-$S/town06_marking_v6_metrics.json}" \
    --crossing-metrics "${CROSSING_METRICS:-$S/town06_metrics_FT1r4_v1.json}" \
    --out-dir "${OUT_DIR:-$S}";;
*) echo "stage? label|gt|infer|marking|crossing|decision"; exit 2;;
esac
