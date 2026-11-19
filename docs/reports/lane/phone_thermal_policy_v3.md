# ThermalPolicy v3 (SEVERE lane every 2nd frame) on Samsung A73 — negative result

Protocol: `phone_thermal_policy_protocol_v3.json` (pre-registered, commit 83ab3f3, before any number). Date 2026-11-04.
Data: `phone_thermal_policy_v3.json` (computed from the run logs), chart `phone_thermal_policy_v3.png`
(`python scripts/phone/thermal_policy_v3_chart.py --runs-root D:/FA26AI71_lane_phone`).

Setup (same for both runs): yolo11n E5 544x960 fp16 GPU + CLRNet-R18 800x320 fp32 ORT XNNPACK 4 threads, async lane, clip
a73_130656_10min.mp4, USB not charging, start after cool-down (thermal NONE, SKIN <= 36 C). Only the SEVERE lane spacing differs.
Reference v2 = `runs_v4/.../stream_544x960_fp16_gpu_app_async_app_xnn4_attempt1` (same build except the policy).

![lane rate and skin temperature](phone_thermal_policy_v3.png)

## Results

| | v2 (SEVERE lane/5, app default) | v3 (SEVERE lane/2) |
|---|---|---|
| Lane results/s, minute 1 | 1.75 | 1.85 |
| Lane results/s, minutes 4–9 | 0.47–0.48 | **1.18–1.20** |
| Lane results/s, minutes 4–10 (L1 metric) | 0.476 | 1.040 (**×2.19**) |
| Lane age p50 / p95 ms | 873 / 2102 | 715 / 1319 |
| Lane call p50 ms | 380 | 372 |
| Pipeline fps_10min | 2.99 | 2.93 (×0.98) |
| det_ms p50 | 69.1 | 69.5 (×1.01) |
| SKIN max / AP max / battery max C | 44.6 / 52.7 / 40.5 | **46.1 / 56.1** / 40.5 |
| Thermal time (s) | NONE 30, LIGHT 30, MOD 90, SEVERE 480 | NONE 30, LIGHT 30, MOD 120, SEVERE 400, **CRITICAL 50** |
| Run end | full 600 s | **stopped by the app at ~546 s (CRITICAL)** |

## Gates

| Gate | Value | Result |
|---|---|---|
| L1 lane rate >= 1.5x v2 (minutes 4–10) | ×2.19 | PASS |
| L2 fps_10min >= 0.90x, det_ms <= 1.10x | ×0.98, ×1.01 | PASS |
| L3 no CRITICAL, battery < 45 C, a frame every minute | CRITICAL for 50 s at ~minute 9, app STOP | **FAIL** |

## Decision

v3 is **not** adopted; ThermalPolicy v2 (SEVERE lane/5) stays the app default. Lane every 2nd frame does deliver
~1.2 lane results/s for 6 minutes, but the A73 skin temperature keeps rising (~0.4 C/min) and crosses into CRITICAL after
about 9 minutes, where the app must stop. v2 plateaus at SKIN ~44.5 C and runs the full 10 min.

## Summary of the lane FPS work on the A73 (2026-11-03..04)

| Step | Effect | Status |
|---|---|---|
| Async lane (lane off the detector path) | pipeline never waits for lane | default |
| ThermalPolicy v2 (degrade instead of pause at SEVERE) | pipeline 1.26 → 2.93 FPS over 10 min | default (`phone_thermal_policy_v2.md`) |
| CLRNet ORT XNNPACK 4 threads | lane call 423 → 282 ms static, 506 → 380 ms in stream, parity 1.0 | default (`phone_lane_gs_v3.md`) |
| int8 800 / 640, 640 fp32 | faster but fail parity G1 or VAL F1 G2 | rejected (`phone_lane_fps_v1.md`) |
| GridSample rewrite, split backbone GPU + head CPU | no gain on the phone | rejected (`phone_lane_gs_v3.md`) |
| SEVERE lane/2 (this report) | lane 0.48 → 1.2/s but CRITICAL after ~9 min | rejected |

Sustained lane rate with the defaults: ~1.75/s in minute 1, ~0.48/s from minute 4 on (thermal cap, not model speed).
Next levers if more sustained lane rate is needed: lower total heat (detector input size or lane every Nth adaptive to SKIN
temperature instead of the coarse thermal status), or an intermediate SEVERE lane/3 measured under the same protocol.
