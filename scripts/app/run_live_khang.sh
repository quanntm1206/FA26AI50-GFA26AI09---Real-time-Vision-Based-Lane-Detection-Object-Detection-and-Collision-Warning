#!/bin/bash
# Live PC backend (research prototype, not a safety system): live_server + Khang runtime v22_pkg10 in WSL.
# Env mirrors Khang's scripts/run_parallel.py (fusion hook inputs); depth maps are not written (hook config depth_out "").
# Usage: run_live_khang.sh [camera_profile_v1.json] [tcp_port] [http_port]
set -euo pipefail
PY=${PY:-~/adas_object_work/.venv/bin/python}
APP=$(cd "$(dirname "$0")/../.." && pwd)
R=${HANDOFF_ROOT:-/mnt/e/wt_khang_proto}
G="$R/Phân chia/Khang/adas-geodepth"
PKG="$R/Phân chia/Integration_Triet_Khang"
CAM=${1:-"$PKG/quan_provides/camera_profiles/a73/20261004_084053.json"}
TCP=${2:-5600}; HTTP=${3:-8765}
OUT_ROOT=${LIVE_OUT_ROOT:-~/adas_live_runs}
RUN="$OUT_ROOT/$(date -u +%Y%m%dT%H%M%SZ)_live"
mkdir -p "$RUN/hook"
# Streamed frames are resized (phone app / phone_sim: longest side STREAM_W, default 960) -> scale the
# camera profile to the stream size, otherwise size-prior range and lateral are wrong by the same factor.
export STREAM_W=${STREAM_W:-960}
"$PY" - "$CAM" "$RUN/camera_stream.json" "$STREAM_W" <<'EOF'
import json, sys
src, dst, w = sys.argv[1], sys.argv[2], int(sys.argv[3])
p = json.load(open(src, encoding="utf-8"))
s = w / float(p["image_width"])
for k in ("fx", "fy", "cx", "cy"):
    p[k] = float(p[k]) * s
p["image_width"], p["image_height"] = w, round(float(p["image_height"]) * s)
p["notes"] = (p.get("notes") or "") + f"\n- live stream: intrinsics scaled by {s:.4f} to {w}x{p['image_height']} (run_live_khang.sh)"
json.dump(p, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
EOF
CAM="$RUN/camera_stream.json"
export PYTHONUTF8=1 HANDOFF_ROOT=$R HANDOFF_MODELS=${HANDOFF_MODELS:-~/khang_proto_v1/models_pkg10}
# lane marking (C16 via vendored rv2/rv3 modules) reads frozen artifacts at import time
export QUAN_LANE_ARTIFACTS=${QUAN_LANE_ARTIFACTS:-/mnt/e/FA26AI71_Quan/artifacts/lane/intrusion_next}
export KHANG_RUNTIME_DIR="$PKG/runtime"
export PYTHONPATH="$APP/src:$APP:$PKG:$G/src:$R/src:$R/object_rv2/parallel_pipeline"
export GEODEPTH_HOOK_CONFIG=${GEODEPTH_HOOK_CONFIG:-~/khang_proto_v1/hook_safegap_nomaps.yaml}
export GEODEPTH_SIZE_PRIOR="$G/results/submission_meta/size_prior_v1.json"
export GEODEPTH_RESIDUAL="$G/results/model/b_shape_ens_48_b_residual.json"
export GEODEPTH_CAMERA="$CAM" GEODEPTH_HOOK_OUT="$RUN/hook"
export GEODEPTH_DEPTH_SHA=${GEODEPTH_DEPTH_SHA:-0000000000000000000000000000000000000000000000000000000000000000}
ARGS=$("$PY" - "$RUN" "$CAM" <<'EOF'
import shlex, sys
from scripts.app.khang_live_args import build_khang_live_argv
argv = build_khang_live_argv(session="live", out_dir=sys.argv[1] + "/runtime", camera=sys.argv[2])
print(" ".join(shlex.quote(a) for a in argv))
EOF
)
echo "RUN_DIR $RUN"
cd "$PKG/runtime"
exec "$PY" -m adas_baselines.app.live_server --backend khang --tcp-port "$TCP" --http-port "$HTTP" \
  --record-dir "${RECORD_DIR:-/mnt/c/adas_demo/sessions}" --khang-args "$ARGS" \
  --marking-onnx "${MARKING_ONNX:-$QUAN_LANE_ARTIFACTS/ed_phone_marking_20261003/marking_c16_ensemble.onnx}"
