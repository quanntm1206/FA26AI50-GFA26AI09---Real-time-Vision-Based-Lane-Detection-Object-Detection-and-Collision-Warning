# AdasTest app test v1 — Galaxy A73 (Snapdragon 778G)

Protocol `docs/reports/app/app_test_protocol_v1.json` (+ amendment 1, 2) and `app_test_protocol_v2.json`; branch `app/exp-test-20261110`.
Phone SM-A736B, adb over Wi-Fi, battery only (`usb_powered=false`), cool-down NONE + SKIN ≤ 34 °C held 120 s. Data: `E:/adastest_data/runs/`
(not in git). Numbers below come from `app_test_v1.json`, `group_d_v1.json`, `kitti_replay_v1.json`, `kitti_v2_dev.json`, `kitti_v2_eval.json`.

## Summary
- **Q1 lane × detector**: winner **CLRNet RFS (CPU) × D-b**, by rule (student fails G1/G3). Mean FPS minutes 5–20: lane off 5.16, RFS 3.51,
  student 4.33, RFS × D-d 3.19. RFS passes R1 (3.51 ≥ 3.31) and L3 on all 3 runs.
- **Q2 depth/TTC (KITTI replay, 16 sequences)**: BEST = **V2-M range + EKF-h TTC**. TTC MAE 37.2 s (app) → 0.60 s; FCW F1 0.096 → 0.510;
  AbsRel 0.0997 → 0.0896. FUc had the lowest AbsRel (0.0792) but failed the FCW-recall guard. Kotlin vs Python parity 80/80 PASS.
- **v2 (dev/eval split)**: lead geo_hold won on dev (F1 0.682 vs 0.585) but on eval the CI95 of dF1 [−0.032, 0.132] includes 0 → "chưa
  phân biệt"; FUc on eval dAbsRel CI95 [−0.022, 0.004] → "chưa phân biệt". Defaults unchanged.
- **Q3 depth/TTC cost on the phone (group C, 600 s each)**: total ms p50 91–92 ms for all 6 variants, FPS (all) 4.97–5.25 → the depth/TTC
  stage cost is within noise.
- **Gates failed by the student UFLDv2 (GPU)**: G1 0.9033 (tolerant 0.9433, lateral deviation on one lane), G3 lane events 0.17–0.33
  (6 reference events, gate 0.90), L3 on A3_r2 (last frame at 969 s).

## Group D — parity / gates
| Item | Result | Gate |
|---|---|---|
| D-d detector parity GPU / CPU | \|dmAP\| 0.0032 / 0.0016, D box match 0.995 / 0.994 | A/C/D PASS |
| RFS lane G1 | 0.9933 | PASS |
| Student lane G1 (strict / tolerant) | 0.9033 / 0.9433 | FAIL |
| Student lane backend | GPU 330/330 | G5 PASS |

## Group A — lane × detector, 3 × 1200 s each (valid runs)
| Config | FPS 5–20 per run | Mean | FPS 0–5 | lane p50 | t MODERATE (mean) |
|---|---|---|---|---|---|
| lane off × D-b | 5.48 / 5.85 / 4.17 | **5.16** | 6.92 | – | 726 s |
| RFS (CPU) × D-b | 2.49 / 4.58 / 3.47 | 3.51 | 5.26 | 386 ms | 152 s |
| student (GPU) × D-b | 4.05 / 4.11 / 4.83 | 4.33 | 6.04 | 97 ms | 331 s |
| RFS × D-d (A4) | 4.60 / 2.44 / 2.54 | 3.19 | 5.16 | 401 ms | 134 s |

![FPS](app_test_fps.png)

Detector p50 stays at 67–70 ms from minute 5 to 20 while FPS falls (e.g. A1_r2 7.4 → 5.6 FPS): the limit is the app thermal FPS cap
(8 / 6 / 5 / 2.5 at NONE / LIGHT / MODERATE / SEVERE), not GPU throttling. This motivates `app_fps_protocol_v1`.

## Group B / v2 — depth and TTC on KITTI replay
![KITTI](kitti_depth_ttc.png)
Details and CIs: `kitti_replay_v1.json` (fixed tracker, amendment 2), `kitti_v2_dev.json`, `kitti_v2_eval.json`, decisions in
`app_test_protocol_v2.json`.

## Group C — depth/TTC variants on the A73 clip (RFS × D-b, 600 s, 1 run each)
| Variant | range / ttc | FPS (all) | total p50 / p95 ms |
|---|---|---|---|
| R0 | app / app | 5.25 | 91 / 143 |
| R1 | v2m / app | 4.98 | 91 / 143 |
| R2 | fuc / app | 4.97 | 92 / 143 |
| T1 | app / ls5 | 5.02 | 91 / 145 |
| T2 | app / ekf_h | 5.03 | 91 / 143 |
| BEST | v2m / ekf_h | 4.98 | 91 / 144 |
A73 distances are qualitative (phone camera not calibrated); only cost is compared (Q3, descriptive).

## Group E — lane events (student G3)
Reference `E_ref_clrnet800` (CLRNet base, async, 1200 s, 6 lane events). Student runs A3_r1 / r2 / r3: match 0.33 / 0.33 / 0.17, no lost
VIOLATION → **G3 FAIL**. For comparison RFS A2_r1 vs the reference: 0.50 (RFS is not held to G3). With 6 events the rate is coarse.
Script `scripts/phone/score_g3.py`.

## Group F — demos
`E:/adastest_data/media/groupF/` (README there): RFS × D-b and student × D-b with V2-M + EKF-h, 180 s screen recordings + screenshots,
charging (not timing runs). Two failed first attempts are kept and documented.

## Deviations
- A2_r3 / A3_r3 first ran USB-powered (cable left after an adb repair) → kept in `A_usb_powered_deviation`, rerun on battery; the queue now
  refuses to start while USB / charger power the phone (commit `dff1b20`).
- Tracker ghost boxes (missed tracks output with frozen boxes, 46 % of A1_r1 track rows) → fixed before group A/B reruns (amendment 2).
- FCW scoring corrected to lead-only (spec), disclosed in `kitti_replay_v1.json`.
- Group F first attempt used a clip not on the phone, second had a locked screen → fixed in `record_demo.ps1`.

## Recommendation
Keep the app default at **RFS (CPU) × D-b + V2-M + EKF-h** for now; lane student and FPS work continue in `app_fps_protocol_v1`
(amendment 1: detector keyframes, thermal v8, replay pipeline, LiteRT 2.x and HTP spikes).
