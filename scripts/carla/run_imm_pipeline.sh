#!/bin/bash
# amendment 65: PC pipeline on the CARLA imminent-collision captures (video, detect, prep, replay, score). Run from WSL (GPU detector).
#   bash scripts/carla/run_imm_pipeline.sh                       # CAP default /mnt/e/carla_imm/capture_imm_v1
#   CAPS="/mnt/e/carla_imm/a /mnt/e/carla_imm/b" bash scripts/carla/run_imm_pipeline.sh
#   EPISODES=ep1,ep2 STEPS="score" PASS2="/mnt/e/carla_imm/capture_imm_v1_p2" bash scripts/carla/run_imm_pipeline.sh
#   STEPS subset of: video detect prep replay score
set -euo pipefail
export DTT_ROOT="/mnt/e/Đồ án"
PY=/home/admin_mugen/adas_exp/.venv/bin/python
PYS=${PYS:-$PY}   # python with pandas + numpy for prep / score
DTT=/mnt/d/FA26AI71_pipe/Distance_TTC_v2
DD=${DD:-/mnt/d/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-d/train/weights/best.pt}
# amendment 75: another detector through the same pipeline: DD=<weights> DET_IMGSZ / DET_CONF / DET_NMS / NAME_MAP (JSON) env vars (unset = OURS defaults)
CAPS=${CAPS:-${CAP:-/mnt/e/carla_imm/capture_imm_v1}}
W=${WORK:-/mnt/e/week_runs/a65/pc}
REPO=/mnt/e/wt_app_test
STEPS=${STEPS:-"video detect prep replay score"}
cd "$REPO"
mkdir -p "$W"/{mp4,cam_raw,cam_in,ego,replay,scores}
want() { [[ " $STEPS " == *" $1 "* ]]; }

# "<capture dir>\t<episode>" of the episodes listed in capture_report.json that have frames, optionally restricted by $EPISODES
"$PYS" - "${EPISODES:-}" $CAPS > "$W/episodes.txt" <<'EOF'
import json, sys
from pathlib import Path
only = {e for e in sys.argv[1].split(",") if e}
for c in sys.argv[2:]:
    cap = Path(c)
    rep = json.load(open(cap / "capture_report.json", encoding="utf-8"))
    for e in rep.get("episodes", []):
        ep = e["name"]
        if (not only or ep in only) and (cap / "frames" / ep / "000000.jpg").is_file():
            print(f"{cap}\t{ep}\t{cap.name}__{ep}")   # id: episode names repeat across the PED maps
EOF
echo "episodes: $(wc -l < "$W/episodes.txt")"

if want video; then   # 1. frames -> 10 fps H.264
  while IFS=$'\t' read -r cap ep id; do
    [ -s "$W/mp4/$id.mp4" ] && continue
    ffmpeg -nostdin -y -loglevel error -framerate 10 -i "$cap/frames/$ep/%06d.jpg" -c:v libx264 -pix_fmt yuv420p "$W/mp4/$id.mp4"
  done < "$W/episodes.txt"
fi

if want detect; then   # 2. detector + tracker + EKF TTC, one run folder per episode
  while IFS=$'\t' read -r cap ep id; do
    [ -s "$W/cam_raw/pcD1ekfh_$id/tracks.csv" ] && continue
    $PY scripts/phone/pc_ttc_kitti.py --dtt $DTT --weights "$DD" --seqs "$id" --video "$W/mp4/$id.mp4" \
      ${DET_IMGSZ:+--imgsz "$DET_IMGSZ"} ${DET_CONF:+--conf "$DET_CONF"} ${DET_NMS:+--nms-iou "$DET_NMS"} ${NAME_MAP:+--name-map "$NAME_MAP"} \
      --sample-fps 10 --fy 640 --cx 640 --cy 360 --cam-h 1.5 ${HORIZON_Y:+--horizon-y "$HORIZON_Y"} --out "$W/cam_raw" < /dev/null >> "$W/detect.log" 2>&1 || echo "detect $id FAIL"
  done < "$W/episodes.txt"
fi

if want prep; then   # 3. cam_in (v2m_m := range_m), ego csvs from frames.jsonl gt_speed_mps, calib; run folders T_<id>
  "$PYS" - "$W" <<'EOF'
import json, math, os, re, shutil, sys
from pathlib import Path
import pandas as pd
w = Path(sys.argv[1])
cam_in, ego_dir = w / "cam_in", w / "ego"
pairs = [l.rstrip("\n").split("\t") for l in open(w / "episodes.txt", encoding="utf-8") if l.strip()]
speeds: dict = {}
for cap in sorted({Path(c) for c, *_ in pairs}):
    with open(cap / "frames.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                speeds.setdefault(f'{cap.name}__{r["episode"]}', []).append((r["t_s"], r.get("gt_speed_mps")))
for cap, _ep, ep in pairs:   # ep = <capture>__<episode> id
    src = w / "cam_raw" / f"pcD1ekfh_{ep}"
    if not (src / "tracks.csv").is_file():
        print("no camera run for", ep); continue
    safe = re.sub(r"[^0-9A-Za-z]", "x", ep)
    dst = cam_in / f"T_{safe}"; dst.mkdir(parents=True, exist_ok=True)
    for f in ("headless.json", "run.json"):
        shutil.copy(src / f, dst / f)
    tr = pd.read_csv(src / "tracks.csv"); tr["v2m_m"] = tr["range_m"]; tr.to_csv(dst / "tracks.csv", index=False)
    rows = sorted(speeds.get(ep, []))
    df = pd.DataFrame({"video_ms": [round(t * 1000) for t, _ in rows],
                       "speed_mps": [float("nan") if v is None else v for _, v in rows]})
    dt = df["video_ms"].diff().median() / 1000.0 if len(df) > 1 else 0.1
    df["along_mps2"] = df["speed_mps"].diff() / dt
    if len(df):
        df.loc[0, "along_mps2"] = 0.0
    df["along_src"] = "diff"
    carla_csv = ego_dir / f"carla_{ep}.csv"
    df.to_csv(carla_csv, index=False)
    link = ego_dir / f"a73_{safe}.csv"
    if link.is_symlink() or link.exists():
        link.unlink()
    try:
        os.symlink(carla_csv.name, link)
    except OSError:
        shutil.copy(carla_csv, link)
first = Path(pairs[0][0])
cam = json.load(open(first / "camera.json", encoding="utf-8"))
v0 = cam["cy"] - cam["fy"] * math.tan(math.radians(abs(cam["camera_pitch_deg"])))
json.dump({"cx": cam["cx"], "v0": v0, "H": cam["camera_height_m"]}, open(w / "calib.json", "w"))
EOF
fi

if want replay; then   # 4. warning rules, camera base (amendment 53 camera base)
  $PY scripts/phone/warn_rules_replay.py --runs "$W/cam_in" --out "$W/replay/camera_base" --variants base >> "$W/replay.log" 2>&1
fi

if want score; then   # 5. lead-time scoring (gate G1/G2, G3 with PASS2)
  ARGS=()
  for c in $CAPS; do ARGS+=(--cap "$c"); done
  for c in ${PASS2:-}; do ARGS+=(--pass2 "$c"); done
  "$PYS" scripts/carla/score_imm.py "${ARGS[@]}" --runs "$W/replay/camera_base" --mode pc --out "${SCORES:-$W/scores}" \
    --emit-schedule "${SCORES:-$W/scores}/schedule.json" | tee "${SCORES:-$W/scores}/score.txt"
fi
echo "IMM PIPELINE DONE $(date +%T)"
