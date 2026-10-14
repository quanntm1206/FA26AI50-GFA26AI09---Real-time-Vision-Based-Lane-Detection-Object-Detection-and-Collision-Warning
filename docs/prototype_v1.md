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

## Results (2026-10-14, evidence index `C:/adas_demo/evidence/index.md`)

Research prototype — not a safety system.

| Demo | Setting | Result |
|---|---|---|
| D1 PC live | phone_sim → WSL live_server (Khang v22_pkg10, GapEngine hybrid_img + LeadHold 2 s) | 20-min run 18,029 frames, 14.7 fps out, e2e p50 73 / p95 140 ms, no crash |
| D1 launcher | `C:/adas_demo/app/ADAS_Prototype.exe` (built by `apps/pc_launcher/build_exe.ps1`) | start → health ≤ 180 s → stop verified with the exe's own commands |
| D2 phone | A73, PC→phone stream, int8 YOLO 320 (Conv QDQ, parity 94 %) + CLRNet, 2 threads, caps 8/6/3 fps | 10 min: 3.04 fps, never SEVERE (LIGHT 1.9 min, MODERATE 5.2 min), battery ≤ 35.4 °C; fp32 run reached SEVERE at 4.3 min |
| D2 modes | camera (aimed at a road video on the PC screen), video replay (SIM speed), PC→phone (recorded GPS) | all three run on device; thermal guard pauses at SEVERE |
| D3 CARLA render | capture v5, 8 episodes, GT panel | agreement 0.79-1.0 where a lead is in range |
| D3 CARLA live | CARLA 0.9.16 → carla_live_client → live_server | 10 fps, agreement 0.73, range AbsRel 0.057, speed error 0.6-1.7 km/h after a 12 s startup transient |

Gaps: G1 far-range lead GO on CARLA v5 (F1 0.881, cov 0-40 0.976, cov 40-80 0.60); G2 KITTI OXTS fused speed p95 0.58 km/h (report); G3 A73 self-calibration NO-GO close (V1 1/8 holdout); G4 lane H3 v2 blocked on human labels (protocol drafted); G5 lane H4 v2 not verifiable in CARLA (Town06 curves have no road mesh).
