#!/usr/bin/env bash
# Build/pull, start the compose stack, wait until healthy, smoke test, write deploy_logs/deploy_<utc>.log.
#   scripts/deploy_local.sh            (PROFILE=gpu default; PROFILE=cpu for a machine without NVIDIA GPU)
# Needs: docker compose v2, curl. DATA_DIR (from .env) must hold KITTI: DATA_DIR/KITTI/Tracking/training/image_02/*/*.png
# Thin wrapper twin: scripts/deploy_local.ps1 (same steps).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PROFILE="${PROFILE:-gpu}"
WAIT_TIMEOUT_S="${WAIT_TIMEOUT_S:-600}"
mkdir -p deploy_logs
LOG="deploy_logs/deploy_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG") 2>&1

log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
fail() { log "FAIL: $*"; exit 1; }

[ -f .env ] || { cp .env.example .env; log "created .env from .env.example"; }
# read KEY=VALUE lines (no shell evaluation); the environment wins over .env, like docker compose does
while IFS='=' read -r k v; do
  case "$k" in ''|\#*) continue ;; esac
  v="${v%%#*}"; v="${v%"${v##*[![:space:]]}"}"
  [ -z "${!k+x}" ] && export "$k=$v"
done < .env

GATEWAY_PORT="${GATEWAY_PORT:-8000}"; FRONTEND_PORT="${FRONTEND_PORT:-8080}"
DATA_DIR="${DATA_DIR:-./data}"
log "profile=$PROFILE root=$ROOT"
docker compose version || fail "docker compose not available"
docker info >/dev/null 2>&1 || fail "docker daemon is not running"

log "pull (registry images) then build (local images)"
docker compose --profile "$PROFILE" pull --ignore-buildable || log "pull failed, building only"
docker compose --profile "$PROFILE" build || fail "build failed"

log "up -d --wait (timeout ${WAIT_TIMEOUT_S}s)"
docker compose --profile "$PROFILE" up -d --wait --wait-timeout "$WAIT_TIMEOUT_S" || { docker compose --profile "$PROFILE" ps -a; fail "stack not healthy"; }
docker compose --profile "$PROFILE" ps

log "smoke: GET /healthz"
curl -fsS "http://localhost:${GATEWAY_PORT}/healthz" || fail "/healthz"
echo

IMG="$(find "$DATA_DIR/KITTI/Tracking/training/image_02" -type f \( -name '*.png' -o -name '*.jpg' \) 2>/dev/null | sort | head -n 1)"
[ -n "$IMG" ] || fail "no KITTI image under $DATA_DIR/KITTI/Tracking/training/image_02 (set DATA_DIR)"
log "smoke: POST /api/frame via frontend proxy :${FRONTEND_PORT} with $IMG"
OUT="$(curl -fsS -F "file=@${IMG}" "http://localhost:${FRONTEND_PORT}/api/frame")" || fail "POST /api/frame"
N="$(printf '%s' "$OUT" | grep -o '"cls"' | wc -l | tr -d ' ')"
log "objects returned: $N"
printf '%s\n' "$OUT" | cut -c1-600
[ "$N" -ge 1 ] || fail "frame returned no objects"
log "OK"
