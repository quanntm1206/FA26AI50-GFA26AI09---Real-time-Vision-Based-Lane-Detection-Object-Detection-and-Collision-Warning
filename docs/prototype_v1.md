# ADAS Prototype v1 — PC live app

Offline research prototype — **not a safety system**.

## Architecture

```
Phone / phone_sim
  |  TCP :5600  ADAS framed messages (hello/frame/sensor/bye)
  v
live_server (PC)
  |- MessageReader -> frame queue (drop oldest) + LiveSpeed
  |- PerceptionBackend (fake | khang)
  |- GapEngine (safe_gap_rule_v2 + select_lead_hybrid)
  |- overlay draw -> MJPEG + overlay.mp4
  |- metrics.jsonl + SSE /events + /api/state
  v
Browser dashboard  HTTP :8765
```

## D1 — run live (fake backend)

```bash
# terminal 1
set PYTHONPATH=src
python -m adas_baselines.app.live_server --backend fake --tcp-port 5600 --http-port 8765 --record-dir C:/adas_demo/sessions

# terminal 2 (optional sensors with --session-dir)
python tools/phone_sim.py --video path/to/clip.mp4 --host 127.0.0.1 --port 5600 --fps 15
```

Open `http://127.0.0.1:8765/`.

## Khang backend

Set `KHANG_RUNTIME_DIR` to the folder containing `parallel_perception.py`, plus `HANDOFF_ROOT` / `HANDOFF_MODELS`. Build argv with:

```bash
python scripts/app/khang_live_args.py --out-dir C:/adas_demo/khang_out --camera path/to/camera.json
python -m adas_baselines.app.live_server --backend khang --khang-args "..." 
```

## Metric definitions

| Metric | Meaning |
|--------|---------|
| `fps_in` | Frames accepted from TCP (after decode) per second |
| `fps_out` | FrameResults emitted per second |
| `dropped_frames` | Frames discarded because the ingest queue (size 2) was full |
| `e2e_latency_ms` | Receive time → FrameResult overlay time (p50/p95) |
| `stage_ms` | Per-model latency from backend (`fake` or Khang fusion rec) |
| `gap.*` | Latest GapEngine output (state, range, required gap, TTC, …) |
| `gpu.*` | Optional `nvidia-smi` snapshot every 2 s |

Session artifacts: `<record-dir>/<session_id>/{overlay.mp4,metrics.jsonl,session.json}`.
