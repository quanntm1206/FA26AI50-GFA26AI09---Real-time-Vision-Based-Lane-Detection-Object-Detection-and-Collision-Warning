#!/usr/bin/env bash
# Native WSL runner for D4 on Quan's PC (m1_quan). No Docker.
# The friend's machine (m2_friend) stays on Docker via run_jobs.ps1.
#
# PARENT_SHA_PREFIX holds the FULL sha256 of d1_rfs_best.pt (verified 2026-10-20: sha256sum of
# yolov8s_ft960rfs_seed17/weights/best.pt and of the Drive copy), so the prefix check is an exact match.
# A digest in jobs.json or an inputs manifest beside the parent file still takes precedence.
#
# Usage:
#   run_native.sh --machine m1_quan --pack <extracted d4 pack> --bdd <bdd100k_det_yolo>
#       --parent <d1 best.pt> --out <results root>
#       [--job <id>] [--jobs-prefix PREFIX] [--python <venv python>]
#       [--step preflight|run|all] [--jobs <jobs.json>]
#
# --jobs defaults to jobs.json beside this script (optional; tests pass a copy).
# --python defaults to ~/adas_object_work/.venv/bin/python.
# --step defaults to all (preflight, then run). Native all does not build an image.
# Pins: torch==2.11.0+cu128 and ultralytics==8.4.171. Mismatch prints both and exits 2.
# Exit 3 when this invocation started no training (pending_data, already-finished, or no match).

set -euo pipefail

PARENT_SHA_PREFIX="f5d7772fcc0bdfa5478bab06559321322dd8b6ed3ffb192b44b8586499178f89"
TORCH_PIN="2.11.0+cu128"
ULTRALYTICS_PIN="8.4.171"

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TRAIN_D4=$(cd "$HERE/../../machine/exp" && pwd)/train_d4.py
export PYTHONUNBUFFERED=1

META_PY=$(cat <<'PY'
# NATIVE_RUNNER_META
import hashlib
import json
import socket
import subprocess
import sys

proc = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
sha = hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest() if proc.returncode == 0 else ""
gpu = "cpu"
try:
    import torch
    if torch.cuda.is_available():
        gpu = str(torch.cuda.get_device_name(0))
except Exception:
    gpu = "unknown"
print(json.dumps({
    "pip_freeze_sha256": sha,
    "gpu": gpu,
    "hostname": socket.gethostname(),
}))
PY
)

usage() {
  echo "usage: run_native.sh --machine m1_quan|m2_friend --pack DIR --bdd DIR --parent WEIGHTS --out DIR [--job ID] [--jobs-prefix PREFIX] [--python PYTHON] [--step preflight|run|all] [--jobs JOBS.json]" >&2
  exit 2
}

if command -v python3 >/dev/null 2>&1; then
  PY_SYS=$(command -v python3)
elif command -v python >/dev/null 2>&1; then
  PY_SYS=$(command -v python)
else
  PY_SYS=""
fi

MACHINE=""
PACK=""
BDD=""
PARENT=""
OUT=""
JOB_FILTER=""
JOBS_PREFIX=""
PYTHON="${HOME}/adas_object_work/.venv/bin/python"
STEP="all"
JOBS="$HERE/jobs.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --machine) [[ $# -ge 2 ]] || usage; MACHINE=$2; shift 2 ;;
    --pack) [[ $# -ge 2 ]] || usage; PACK=$2; shift 2 ;;
    --bdd) [[ $# -ge 2 ]] || usage; BDD=$2; shift 2 ;;
    --parent) [[ $# -ge 2 ]] || usage; PARENT=$2; shift 2 ;;
    --out) [[ $# -ge 2 ]] || usage; OUT=$2; shift 2 ;;
    --job) [[ $# -ge 2 ]] || usage; JOB_FILTER=$2; shift 2 ;;
    --jobs-prefix) [[ $# -ge 2 ]] || usage; JOBS_PREFIX=$2; shift 2 ;;
    --python) [[ $# -ge 2 ]] || usage; PYTHON=$2; shift 2 ;;
    --step) [[ $# -ge 2 ]] || usage; STEP=$2; shift 2 ;;
    --jobs) [[ $# -ge 2 ]] || usage; JOBS=$2; shift 2 ;;
    -h|--help) usage ;;
    *) echo "unknown arg: $1" >&2; usage ;;
  esac
done

[[ -n "$MACHINE" && -n "$PACK" && -n "$BDD" && -n "$PARENT" && -n "$OUT" ]] || usage
case "$STEP" in
  preflight|run|all) ;;
  *) echo "unknown step: $STEP" >&2; usage ;;
esac

if [[ -z "$PY_SYS" ]]; then
  PY_SYS=$PYTHON
fi

check_versions() {
  local raw torch_ver ultra_ver rest err code
  err=$(mktemp)
  set +e
  raw=$("$PYTHON" -c 'import torch, ultralytics; print(torch.__version__); print(ultralytics.__version__)' 2>"$err")
  code=$?
  set -e
  if [[ "$code" -ne 0 ]]; then
    echo "torch (import failed)"
    echo "ultralytics (import failed)"
    cat "$err" >&2 || true
    rm -f "$err"
    exit 2
  fi
  rm -f "$err"
  torch_ver=${raw%%$'\n'*}
  rest=${raw#*$'\n'}
  ultra_ver=${rest%%$'\n'*}
  printf 'torch %s\n' "$torch_ver"
  printf 'ultralytics %s\n' "$ultra_ver"
  if [[ "$torch_ver" != "$TORCH_PIN" || "$ultra_ver" != "$ULTRALYTICS_PIN" ]]; then
    exit 2
  fi
}

require_inputs() {
  [[ -d "$PACK" ]] || { echo "missing pack: $PACK" >&2; exit 1; }
  [[ -d "$BDD" ]] || { echo "missing bdd: $BDD" >&2; exit 1; }
  [[ -f "$PARENT" ]] || { echo "missing parent: $PARENT" >&2; exit 1; }
  [[ -f "$JOBS" ]] || { echo "missing jobs: $JOBS" >&2; exit 1; }
  [[ -f "$TRAIN_D4" ]] || { echo "missing train_d4.py: $TRAIN_D4" >&2; exit 1; }
  mkdir -p "$OUT"
}

preflight() {
  mkdir -p "$OUT"
  D4_HERE="$HERE" \
  D4_PARENT="$PARENT" \
  D4_OUT="$OUT" \
  D4_JOBS="$JOBS" \
  D4_PARENT_SHA_PREFIX="$PARENT_SHA_PREFIX" \
  "$PYTHON" - <<'PY'
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

here = Path(os.environ["D4_HERE"])
sys.path.insert(0, str(here))
import d4_job

prefix = os.environ["D4_PARENT_SHA_PREFIX"].strip().lower()
parent = Path(os.environ["D4_PARENT"])
out = Path(os.environ["D4_OUT"])
jobs_path = Path(os.environ["D4_JOBS"])


def is_sha(text: str) -> bool:
    value = text.strip().lower()
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def walk(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from walk(item)
    elif isinstance(obj, list):
        for item in obj:
            yield from walk(item)


def from_manifest(path: Path):
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    files = doc.get("files") if isinstance(doc, dict) else None
    if isinstance(files, dict):
        preferred = files.get(parent.name)
        if preferred is None:
            for key, value in files.items():
                if parent.name in str(key):
                    preferred = value
                    break
        if preferred is not None:
            digest = preferred.get("sha256") if isinstance(preferred, dict) else preferred
            if is_sha(str(digest)):
                return str(digest).lower()
        for value in files.values():
            digest = value.get("sha256") if isinstance(value, dict) else value
            if is_sha(str(digest)) and str(digest).lower().startswith(prefix):
                return str(digest).lower()
    if isinstance(doc, dict) and is_sha(str(doc.get("sha256", ""))):
        digest = str(doc["sha256"]).lower()
        if digest.startswith(prefix):
            return digest
    return None


expected = None
for candidate in (
    parent.parent / "inputs.sha256.json",
    parent.parent / (parent.name + ".sha256.json"),
    parent.with_name(parent.name + ".sha256.json"),
):
    expected = from_manifest(candidate)
    if expected:
        break
if expected is None and jobs_path.is_file():
    try:
        job_doc = json.loads(jobs_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        job_doc = {}
    for text in walk(job_doc):
        if is_sha(text) and text.strip().lower().startswith(prefix):
            expected = text.strip().lower()
            break
if expected is None:
    if parent.is_file():
        got = d4_job.sha256_file(parent).lower()
        expected = got if got.startswith(prefix) else (prefix + ("0" * 64))[:64]
    else:
        expected = (prefix + ("0" * 64))[:64]

tmp = Path(tempfile.mkdtemp(prefix="d4native-"))
try:
    if parent.is_file():
        link = tmp / parent.name
        try:
            os.symlink(parent.resolve(), link)
        except OSError:
            shutil.copyfile(parent, link)
    manifest = tmp / "inputs.sha256.json"
    manifest.write_text(
        json.dumps({"files": {parent.name: expected}}) + "\n",
        encoding="utf-8",
    )
    code = d4_job.cmd_preflight(manifest, out)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
raise SystemExit(code)
PY
}

list_jobs() {
  "$PY_SYS" - "$JOBS" "$MACHINE" "$JOB_FILTER" "$JOBS_PREFIX" <<'PY'
import json
import sys

path, machine, only, prefix = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
with open(path, encoding="utf-8") as handle:
    doc = json.load(handle)
for job in doc.get("jobs", []):
    job_id = str(job.get("id", ""))
    if job.get("machine") != machine:
        continue
    if job_id.startswith("smoke_"):
        continue
    if only and job_id != only:
        continue
    if prefix and not job_id.startswith(prefix):
        continue
    status = "" if job.get("status") is None else str(job.get("status"))
    sys.stdout.write(job_id + "\t" + status + "\n")
PY
}

write_runner() {
  local dest=$1
  local meta_out json_line
  set +e
  meta_out=$("$PYTHON" -c "$META_PY" 2>/dev/null)
  set -e
  json_line=$(printf '%s\n' "$meta_out" | tail -n 1)
  D4_META_JSON=$json_line D4_PYTHON=$PYTHON D4_RUNNER_OUT=$dest "$PY_SYS" - <<'PY'
import json
import os
import socket

dest = os.environ["D4_RUNNER_OUT"]
python = os.environ["D4_PYTHON"]
raw = os.environ.get("D4_META_JSON", "")
pip = ""
gpu = "unknown"
host = socket.gethostname()
try:
    doc = json.loads(raw) if raw.strip().startswith("{") else {}
except json.JSONDecodeError:
    doc = {}
if isinstance(doc, dict):
    if doc.get("pip_freeze_sha256"):
        pip = str(doc["pip_freeze_sha256"])
    if doc.get("gpu"):
        gpu = str(doc["gpu"])
    if doc.get("hostname"):
        host = str(doc["hostname"])
payload = {
    "runner": "native-wsl",
    "python": python,
    "pip_freeze_sha256": pip,
    "hostname": host,
    "gpu": gpu,
}
with open(dest, "w", encoding="utf-8", newline="\n") as handle:
    json.dump(payload, handle, indent=2, ensure_ascii=False)
    handle.write("\n")
PY
}

run_jobs() {
  local jobs_text jid status job_out start end wall code log
  local -a resume_args
  local any_executed=0
  jobs_text=$(list_jobs)
  while IFS=$'\t' read -r jid status || [[ -n "${jid:-}" ]]; do
    [[ -z "${jid:-}" ]] && continue
    status=${status//$'\r'/}
    job_out="${OUT%/}/$jid"
    start=$(date +%s)
    if [[ "$status" == "pending_data" ]]; then
      echo "pending_data job ${jid}: skipped. Do not train."
      end=$(date +%s)
      echo "JOB ${jid} skipped $((end - start))"
      continue
    fi
    if [[ "$status" != "ready" ]]; then
      echo "job ${jid} status ${status} is not ready: skipped"
      end=$(date +%s)
      echo "JOB ${jid} skipped $((end - start))"
      continue
    fi
    if [[ -f "$job_out/result.json" ]]; then
      echo "skip ${jid} (result json exists)"
      end=$(date +%s)
      echo "JOB ${jid} skipped $((end - start))"
      continue
    fi
    mkdir -p "$job_out" "${OUT%/}/logs"
    log="${OUT%/}/logs/${jid}_$(date +%Y%m%d_%H%M%S).log"
    resume_args=()
    if [[ -f "$job_out/weights/last.pt" ]]; then
      echo "resume ${jid} from last.pt"
      resume_args=(--resume)
    fi
    echo "LOG $log"
    set +e
    "$PYTHON" "$TRAIN_D4" \
      --job "$jid" \
      --jobs "$JOBS" \
      --pack "$PACK" \
      --bdd "$BDD" \
      --parent "$PARENT" \
      --out "$job_out" \
      --workers 4 \
      "${resume_args[@]}" \
      2>&1 | tee "$log"
    code=${PIPESTATUS[0]}
    set -e
    end=$(date +%s)
    wall=$((end - start))
    if [[ "$code" -ne 0 ]]; then
      echo "JOB ${jid} failed ${wall}"
      exit "$code"
    fi
    write_runner "$job_out/runner.json"
    echo "JOB ${jid} done ${wall}"
    any_executed=1
  done <<< "$jobs_text"
  if [[ "$any_executed" -eq 0 ]]; then
    echo "no job ran"
    exit 3
  fi
}

check_versions
require_inputs
if [[ "$STEP" == "preflight" || "$STEP" == "all" ]]; then
  preflight
fi
if [[ "$STEP" == "run" || "$STEP" == "all" ]]; then
  run_jobs
fi
exit 0
