# Lane latency variants on Samsung A73 — protocol v3 results (`phone_lane_gs_protocol_v3.json`)

Date 2026-11-04. Static bench: CULane VAL 330 images (`culane_val330`, deleted from the phone by `-Stage cleanup`), phone USB not
charging, thermal max MODERATE during all static runs. Raw: `D:\FA26AI71_lane_phone\runs_v3`, `runs_v4`.

## Static latency (infer p50) and parity G1 (vs PC fp32 replica, 300 images)

| Variant | ORT threads | infer p50 ms | split: bn GPU / head / copy ms | G1 all-lanes match |
|---|---|---|---|---|
| clrnet800 (v1 baseline) | default | 423.2 | – | 1.0 (v1) |
| clrnet800 | 4 | 422.1 | – | 1.0 |
| **clrnet800** | **xnnpack4** | **282.2** | – | **1.0** |
| clrnet800_gs (GridSample → Gather) | default | 433.6 | – | not scored |
| clrnet800_gs | xnnpack4 | 317.0 | – | not scored |
| clrnet800_split_gs | default | 425.4 | 96.1 / 230.7 / 98.5 | – |
| clrnet800_split_gs | 4 | 424.4 | 96.2 / 229.7 / 98.5 | 0.997 |
| clrnet800_split_gs | xnnpack4 | load failed (330 item errors) | – | – |
| clrnet640_split_gs | default | 358.9 | 63.5 / 230.4 / 65.3 | – |
| clrnet800_int8 (v1) | default | 272.2 | – | 0.827 (fails G1) |

Findings:
- XNNPACK EP with 4 threads cuts the fp32 800 call by 33 % with identical output (same model file → VAL F1 0.805368 holds, G2).
- The GridSample rewrite is exact and 27 % faster on the PC head, but **slower on the phone** (433 vs 423 ms default, 317 vs 282 xnnpack4).
- Split graph (backbone fp16 GPU delegate + head ORT CPU) does not pay off: the head alone costs 230 ms on the phone CPU and the
  NCHW/NHWC copies 65–98 ms; total ≈ the plain CPU model.
- First phone attempt of the `gs` files failed to load on ORT Android 1.20 (unnamed nodes, amendment 1); fixed and rerun.

## Stream, 10 min, async lane, ThermalPolicy v2, clrnet800 xnnpack4 (vs default threads, same day)

| Run | fps_10min | first 2 min | min FPS/min | lane ms p50 | lane results/s | lane age p50/p95 ms | SEVERE s | det p50 |
|---|---|---|---|---|---|---|---|---|
| async v2, default threads | 2.930 | 4.87 | 2.33 | 505.8 | 0.611 | 1150 / 2151 | 490 | 68.7 |
| **async v2, xnnpack4** | **2.990** | **5.03** | **2.37** | **379.5** | **0.659** | **873 / 2102** | 480 | 69.1 |

- Lane call in the stream −25 % (506 → 380 ms), lane age p50 −24 %, lane results/s +8 %. det p50 69.1 ≤ 1.10 × 67.3 (G4 PASS),
  SEVERE not longer (480 vs 490 s).
- G3 (lane events vs reference ±0.5 s) formally FAILS (1 of 2 matched), but the clip yields only 2–3 events per run at 2.4 FPS and
  even sync vs async with the same model matches 0 of 3: at this frame rate G3 measures frame sampling, not model behaviour. Model
  output parity is covered by G1 = 1.0. Recorded as a limitation of G3 at thermally capped FPS.

Decision: `LANE_THREADS_DEFAULT = "xnnpack4"` for clrnet800 in the app.

## Why lane FPS is still ~0.66/s and what is next
After ~3 min the A73 sits in SEVERE; ThermalPolicy v2 caps 2.5 FPS with lane on every 5th frame → at most 0.5 lane results/s, no
matter how fast the model is. The model is no longer the limit (380 ms → up to 2.6 calls/s). Raising lane rate now needs a policy
change (for example lane every 2nd frame at SEVERE with async lane), which costs heat; this is a user decision, proposed, not applied.
