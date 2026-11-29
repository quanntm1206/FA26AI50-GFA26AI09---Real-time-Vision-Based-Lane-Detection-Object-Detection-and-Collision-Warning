# ThermalPolicy v2 on Samsung A73 — results (protocol `phone_thermal_policy_protocol_v2.json`)

Date 2026-11-04. Detector yolo11n E5 544x960 fp16 GPU, lane clrnet800 fp32, clip a73_130656_10min.mp4 600 s, USB not charging,
cool-down NONE + SKIN <= 36 C, official run = attempt1. Raw stats: `D:\FA26AI71_lane_phone\runs_tp2\stats.json`.

| Run | fps_10min | first 2 min | min FPS/min | SEVERE s | det p50 ms | lane results/s | lane age p50/p95 ms | AP / SKIN / BAT max C |
|---|---|---|---|---|---|---|---|---|
| sync, v1 (current app) | 1.263 | 3.03 | 0.00 (min 6-10 paused) | 340 | 67.3 | 0.655 | 662 / 1682 | 50.5 / 42.1 / 38.9 |
| async, v1 | 1.315 | 4.05 | 0.00 (min 5-10 paused) | 400 | 68.5 | 0.803 | 1024 / 2150 | 52.2 / 42.1 / – |
| sync, v2 | 2.565 | 3.36 | 2.17 | 430 | 67.9 | 0.563 | 817 / 1870 | 52.0 / 43.9 / – |
| **async, v2** | **2.930** | **4.87** | **2.33** | 490 | 68.7 | 0.611 | 1150 / 2151 | 53.0 / 44.3 / 40.2 |

Gates:
- T1 improve: 2.930 / 1.263 = **2.32x >= 1.25 → PASS**
- T2 never blind: async v2 has frames every minute (min 2.33 FPS), no gap > 2 s → **PASS**
- T3 safety: no CRITICAL, battery max 40.2 C < 45, det p50 68.7 / 67.3 = 1.02 <= 1.10 → **PASS**

Decision (pre-registered rule): ThermalPolicy v2 + async lane becomes the app default.

Caveat (honest): the pipeline is never blind any more, but **lane throughput itself did not rise** (0.61 vs 0.66 lane results/s):
after ~3 min the phone sits in SEVERE, v2 caps 2.5 FPS with lane every 5th frame, and one CLRNet 800 call still costs ~500 ms on CPU.
SEVERE time grows with v2 (490 s vs 340 s) because the phone keeps working instead of idling. Lane FPS work continues under
protocol v3 (GridSample rewrite, split backbone GPU + head CPU, thread configs).
