# ADAS Prototype v1 — evidence index (research prototype, NOT a safety system)

Generated 2026-10-14. Code: branches `feature/adas-prototype-v1` (PC app, CARLA demo), `feature/adas-proto-android` (phone app), `cursor/safe-gap` (risk/eval), `cursor/self-calib` (G3), `lane/rv3-h4v2` (G5).

## D1 — PC live app (phone as camera; phone_sim replays A73 video + recorded GPS/IMU)
| File | What |
|---|---|
| D1/dashboard_full_1920.png, D1/dashboard_phone_sim_too_close_*.jpg | browser dashboard (state card, speed ± σ, lead range, required gap, latency table, GPU, charts) |
| D1/d1_phone_sim_a73_overlay.mp4, D1/d1_still_{SAFE,TOO_CLOSE}_*.png | overlay video (4,716 frames) + stills |
| D1/d1_20min_run_excerpt_t300_120s.mp4, D1/d1_10min_summary.json | 20-min continuous run: 18,029 frames, 14.7 fps, e2e p50 73 / p95 140 ms (full video in D:/adas_demo_sessions/sessions_10min) |
| C:/adas_demo/app/ADAS_Prototype.exe | one-click launcher (start WSL backend, Edge app window, adb reverse/forward, demo clip) |

## D2 — phone app (on-device, Samsung A73)
| File | What |
|---|---|
| D2/camera_pcscreen_v2_*.png, D2/d2_camera_pcscreen_v2.mp4 | camera mode aimed at the PC screen playing a road video (3.7 fps) |
| D2/pc2phone_v2_*.png, D2/d2_pc_to_phone_v2.mp4, D2/run_pc2phone_v2/ | PC→phone stream: phone processes frames + recorded GPS on-device (speed 59 km/h GPS(PC), lanes, boxes) |
| D2/replay_v3_*.png, D2/d2_video_replay_v2.mp4, D2/run_replay_v3/ | video-replay mode (SIM speed 58 km/h → required gap 32.2 m); thermal guard LIGHT→MODERATE→SEVERE pause logged |
| D2/run_d2_10min/, D2/d2_10min_t*x2min.png | 10-min fp32 run: SEVERE at 4.3 min, 2.71 fps (targets missed) |
| D2/run_d2e8_10min/, D2/d2e8_10min_t*.png | 10-min re-test with int8 YOLO + 2 threads + caps 8/6/3 fps (see summary) |

## D3 — CARLA
| File | What |
|---|---|
| D3/render_v5_hybrid_img/index.md (+ per-episode demo.mp4, stills) | offline render with GT panel, P1 v2 selection (capture v5) |
| D3/render_v4/ | same with the old selection (before G1 fix) |
| D3/live_ep5_overlay.mp4, D3/live_dashboard_ep5_small.jpg, D3/live_ep5_summary.json | live CARLA → live_server (10 fps, agreement 0.73, range AbsRel 0.057) |

## D1 with the real phone (2026-10-14)
| File | What |
|---|---|
| D1/d1_real_phone_stream_video_dashboard_before_gpsfix.jpg | A73 streams a stored clip as its camera to the PC (30 fps in, 21 out) - speed 0 before the GPS fix |
| D1/d1_real_phone_stream_too_close.jpg, D1/d1_real_phone_stream_safe.jpg | after fix: 29.8 fps in / 20 fps out, speed 57-59 km/h from the clip's GPS, TOO_CLOSE (18 m vs 32.7 m) and SAFE (32.7 m vs 31.6 m) |

