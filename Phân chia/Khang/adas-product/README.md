# adas-product (Task 3)

Forward-collision-warning product: a React UI, a FastAPI gateway (history, jobs, feedback), a FastAPI inference service
that runs the vendored ADAS pipeline (YOLOv8s detector + tracker, CLRNet lanes, range/TTC with fusion), and a
Postgres + Prometheus + Grafana stack, all started by one `docker compose`.

## Architecture

```
 browser ──:8080──▶ frontend (nginx, React SPA)
                      │  /api/*  /healthz   (reverse proxy)
                      ▼
                  gateway :8000  (FastAPI, Swagger /docs)
                   │   │  └─ /metrics ──────────────┐
                   │   └─ SQL ──▶ postgres :5432     │
                   │            (history, feedback)  │
                   │  HTTP                           ▼
                   ▼                           prometheus :9090 ──▶ grafana :3000
              inference :9000 ── /metrics ────────▲        (dashboard "ADAS product overview")
              (vendored ADAS pipeline, GPU or CPU)
                   ▲
   models  (read-only, ${MODELS_DIR})      shared volume /shared (uploads, job frames.jsonl + overlay.mp4)
```

- `services/inference`: `POST /infer/frame`, `POST /infer/video`, per-session tracker/TTC/FUc state, `/metrics`.
- `services/gateway`: `POST /api/frame`, `POST /api/jobs` (queue, progress, frames, video), `GET /api/history`,
  `POST /api/feedback`, `/healthz`, `/metrics`. Frame response: `objects`, `lanes`, `fcw_level`, `fuc_status`,
  `ms` (number, end-to-end ms), `ms_detail` (per stage: `detect_track`, `lane`, `fusion`, `e2e`), `history_saved`.
- `frontend/`: standalone React 18 + Vite app (own README), MSW mocks for tests/dev.
- `vendor/`: ADAS_Pipeline_v1 @ c0e7743, Distance_TTC_v2 @ f4c7ada, FA26AI71 baselines @ f4332e7, written by
  `scripts/vendor_sync.py` from pinned commits (`--check --against-git` verifies it; never edit by hand).
- `uat/`: SUS questionnaire, task protocol and scoring script for the user acceptance test.

## Quick start

```bash
cp .env.example .env                      # defaults are fine locally; set your own POSTGRES_/GRAFANA_ passwords
python scripts/fetch_models.py            # models -> $MODELS_DIR (default ./models), sha256-checked
docker compose --profile gpu up -d --build   # NVIDIA GPU + Docker GPU support
# no GPU:  docker compose --profile cpu up -d --build
```

| What | URL |
|---|---|
| UI | http://localhost:8080 |
| Gateway Swagger | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana (dashboard "ADAS product overview") | http://localhost:3000 |

One-shot with smoke test and a log in `deploy_logs/`: `scripts/deploy_local.sh` (or `scripts/deploy_local.ps1`;
`PROFILE=cpu` for CPU). Models until the GitHub release is published:
`python scripts/fetch_models.py --local-src <dir shaped like MODELS_DIR>`.

Models (`configs/models.lock.json`: name, path, size, sha256): `object/yolov8s_best.pt`, `object/d1_rfs_960.onnx`,
`marking_c16_ensemble.onnx`, `lane_onnx/clrnet-r18.onnx`, `lane_artifacts/` (shipped as `lane_artifacts.tar.gz`).
`scripts/pack_models.py --out DIR` builds the release assets (files, tar.gz, `SHA256SUMS`); it uploads nothing.

## Environment (`.env`, all in `.env.example`)

| Variable | Default | Meaning |
|---|---|---|
| `MODELS_DIR` | `./models` | model weights, mounted read-only at `/models` |
| `DATA_DIR` | `./data` | host only: KITTI root used by the deploy smoke test and `-m models` tests |
| `FRONTEND_PORT` / `GATEWAY_PORT` / `INFERENCE_PORT` | 8080 / 8000 / 9000 | published host ports |
| `POSTGRES_PORT` / `PROMETHEUS_PORT` / `GRAFANA_PORT` | 5432 / 9090 / 3000 | published host ports |
| `POSTGRES_DB` / `POSTGRES_USER` | `adas` / `adas` | database name and user |
| `POSTGRES_PASSWORD` | `change-me-local-only` | placeholder, local only: set your own |
| `CORS_ORIGINS` | `http://localhost:8080,http://localhost:5173` | gateway CORS list |
| `MAX_IMAGE_MB` / `MAX_VIDEO_MB` | 10 / 500 | upload limits |
| `MAX_QUEUE` / `JOB_WORKERS` | 8 / 1 | queued jobs before HTTP 503 / parallel video jobs |
| `INFERENCE_TIMEOUT_S` / `JOB_TIMEOUT_S` | 30 / 3600 | one frame / one video |
| `DETECTOR_BACKEND` | `pt` | `pt` or `onnx` |
| `MAX_SESSIONS` / `SESSION_TTL_S` | 16 / 300 | tracking sessions kept by inference |
| `MODELS_BASE_URL` | release `task3-models-v1` URL | where `fetch_models.py` downloads from |
| `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` | `admin` / `change-me-local-only` | Grafana login (placeholder password) |

## Tests

```bash
pip install -r requirements-dev.txt && pytest -q          # backend, CPU, no models (needs no Docker)
pytest -q uat                                              # SUS scoring
ruff check .
MODELS_DIR=... DATA_DIR=... pytest -q -m models            # real weights on 3 KITTI frames
cd frontend && npm ci && npm run build && npm test         # UI: typecheck + build + vitest (MSW mocks)
python scripts/vendor_sync.py --check --against-git        # vendored code equals the pinned commits
```

## Load test

`loadtest/` (Locust, `pip install -r requirements-load.txt`): `locustfile.py` (one tracking session per simulated user,
`POST /api/frame` : `GET /healthz` = 10 : 1 through the frontend proxy :8080), `run_loadtest.sh` / `.ps1` (steps 1, 5, 10, 20, 50, 100
users x 120 s, warm-up, `docker stats` + `nvidia-smi` every 10 s), `summarize.py` (summary.json / summary.md, thresholds p95 > 1000 ms or
failures > 1 %). Needs `DATA_DIR` (KITTI). Results: `results/loadtest_<utc>/`; screenshots: `loadtest/screenshots.py` -> `results/screenshots/`.

Runs on the RTX 5060 Ti host (`failures %` / p95 of `/api/frame` at 100 users, from each `summary.md`):

| run | folder | setup | 100 users |
|---|---|---|---|
| A | `results/loadtest_20261112T075322Z` | default `MAX_SESSIONS=16`, before the fix | failures 86.28 % (503: 6838), p95 560 ms |
| B | `results/loadtest_20261112T080750Z` | workaround `MAX_SESSIONS=128`, before the fix | failures 0.00 %, p95 1800 ms |
| C | `results/loadtest_20261112T083515Z` | default `MAX_SESSIONS=16`, after the fix | failures 0.00 %, p95 1500 ms |

Bug (run A): `Engine.get_session()` evicted the oldest session beyond `MAX_SESSIONS` and called `Session.close()` (`pipe = None`) while another request on
that session was queued on the inference lock, giving 503 `AttributeError: 'NoneType' object has no attribute 'process'`. Fix (commit `addfce1`): sessions are
reference-counted, only idle sessions are evicted (a busy table may exceed `MAX_SESSIONS` temporarily), close happens outside the table lock, and an evicted
session gets fresh state on its next frame; `tests/test_engine_sessions.py` reproduces it without models. In run C the 100-user step is limited by latency
(threshold reached by p95 > 1000 ms), no longer by errors.

## CI (GitHub Actions)

`.github/workflows/khang-product.yml` at the repo root; runs only when this folder or the workflow file changes
(push, pull request, or manual `workflow_dispatch`). Jobs:

1. `lint-test`: `ruff check .`, `pytest -q`, `pytest -q uat`, `python scripts/vendor_sync.py --check` (CPU torch wheels, pip cache).
2. `frontend`: `npm ci`, `npm run build` (typecheck + bundle), `npm test`.
3. `docker` (after 1 and 2): builds the gateway, frontend and the inference **CPU** variant. Pushes to GHCR on push and
   manual runs, never on pull requests (those only build).
4. `smoke` (after 3, not on pull requests): pulls the images of that run, fetches the models from the GitHub Release
   `task3-models-v1` (`python scripts/fetch_models.py --repo <owner/repo> --tag task3-models-v1`, sha256-verified),
   `docker compose --profile cpu up -d --wait`, then checks `/healthz` (device `cpu`, models loaded, DB ok). If the release
   does not exist yet it prints `::warning::models release task3-models-v1 not found; smoke skipped` and the job
   succeeds without having tested anything: read the warning, a green tick here is not a passed smoke test. No test
   image is committed, so `POST /api/frame` is not part of the CI smoke (`scripts/deploy_local.sh` does that with KITTI).

**Why the GPU image is built locally:** it is about 24 GB (CUDA base, CUDA 12.8 torch, CUDA 13 libraries for onnxruntime)
and does not fit the disk of a GitHub-hosted runner, and the runners have no GPU. Build it on a machine with an NVIDIA
GPU: `docker compose --profile gpu up -d --build`.

**Images** (lowercase owner, tags `<7-char sha>` and `<branch slug>`):
`ghcr.io/<owner>/adas-product-gateway`, `ghcr.io/<owner>/adas-product-frontend`, `ghcr.io/<owner>/adas-product-inference-cpu`.
Models can also be fetched from another release: `--repo OWNER/REPO --tag TAG` (env `MODELS_REPO`, `MODELS_TAG`).

## How parity with ADAS_Pipeline_v1 was checked

`scripts/parity_check.py` runs the original `scripts/01_run.py --fusion` (reference, built from a clean
`git archive` of the pinned commit) and the product `Engine` on the same KITTI Tracking frames, then compares per
frame: object count, FCW level, lane polylines, and for every object pair (same class, box within 1e-3 px) the
distance `z_m` and `ttc_s`. Results are in `results/parity_*.json` (config sha256, vendored commits, lane providers
of both sides). Environment: `ADAS_REF_REPO`, `ADAS_REF_PYTHON`, `ADAS_REF_ENV`, `MODELS_DIR`, `DATA_DIR`.
`results/compose_check_*.json` records the Docker run (images, build times, memory, health, smoke).
