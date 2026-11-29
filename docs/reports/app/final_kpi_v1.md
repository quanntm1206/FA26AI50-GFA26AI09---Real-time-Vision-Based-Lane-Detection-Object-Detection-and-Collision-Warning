# Final KPI v1: AdasTest on Galaxy A73 (DRAFT 2026-11-22, not released)

Status: **draft**.
- Release, Drive upload, PR and DATA_LOCATIONS wait for the owner.
- The A73 4×20-min KPI on the final default has not been run as one consecutive block yet.

Branch `app/exp-test-20261110`. Default commit cc90dc9 (amendment 16), docs up to 0662cca.
APK: adastest debug built from 41fa78a, sha256 prefix `D161611995630D68`. It is not in git and not uploaded.

## Interactive default (app opened without extras)
| Setting | Value |
|---|---|
| range / ttc | v2m / ekf_h |
| ttc_gate | on40 |
| det | D-d 544x960 fp16, adaptive |
| lane_every | speed |
| lane_smooth | v2 |
| box_smooth | on |
| lane_model | ufldv2s800_a13d2_htp |
| thermal_policy | app_v9 |

Evidence: smoke `run.json` 20261122_104949 (`docs/reports/app/default_s7_v16.md`).

## KPI table

| KPI | target | value | status | source |
|---|---|---|---|---|
| Phone KITTI false warnings | <= 1.0 /min | 1.637 /min | **NOT MET** | `D:/FA26AI71_d4/out/amend16/kitti_phone_default.json` (runs `E:/adastest_data/runs/amend16_kitti/G1def_`) |
| Phone KITTI FCW recall | >= 0.70 | 0.709 | met | same |
| Phone KITTI missed events | <= 2 / 10 | 2 / 10 | met | same |
| A73 mean FPS per 20-min run | >= 10 | 12.64 / 12.20 (G1 A1 / A2) | met in the runs so far | `score_abba.ps1 -Name G1`, runs `E:/adastest_data/runs/amend12_G1/G1_A*` |
| A73 real warning at 560 s | kept in every run | kept (A1, A2) | met in the runs so far | same, labels a12 |
| A73 false warnings (labels a12) | <= 1 per run | 0 / 0 | met in the runs so far | same |
| A73 lane G3 | >= 0.90 | 0.943 / 0.951 | met in the runs so far | same |
| A73 top gap | <= 10 px | 5.3 / 5.3 | met in the runs so far | same |
| A73 default when hot (G3 A1 / A2, MODERATE) | FPS >= 10, 560 s kept | 9.80 / 5.17 Hz; 560 s **lost** in both | **NOT MET** | `thermal_fps_v18.md`, runs `E:/adastest_data/runs/amend12_G3/G3_A*` |
| A73 4 consecutive 20-min runs on battery incl. hot | all of the above in all 4 | not run as one block; the hot runs above already fail | **NOT MET (expected)** | — |

**Caveat.**
- The G1 A runs were cooled down before each run and stayed at thermal LIGHT or lower: all KPIs met.
- The G3 A runs (same default, hot phone) miss FPS and the marginal 560 s warning. The lead's minimum TTC there is 2.77 s vs the
  2.7 s threshold.

## Amendments 13–19 (negative results included)

| # | question | result | report |
|---|---|---|---|
| 13 | lane student D2 (a13d2) | PASS; owner approved; default lane model | `lane_stability_methods.md` |
| 14 | Khang v13 depth D5 / L1 vs v2m | phone KITTI NOT PASS (AbsRel CI crosses 0; false 2.92 > 2.69) | `range_ttc_v13.md` |
| 15 | T3 TTC rules vs ekf_h under on40 | NO-GO (false 0.68–0.83 vs 0.60 offline) | `ttc_t3_v15.md` |
| 16 | default = S0 vs S7 (lane_every 3) | S7 PASS_conditional (G3 −0.025); owner chose S0; default changed | `default_s7_v16.md` |
| 17 | VRU TTC rules V1 / V2 / V3 | NO-GO offline (the replay level function was biased) | `vru_ttc_v17.md` |
| 18 | thermal_policy app_v10 (MODERATE headroom cap 10) | FAIL: B 8.90 / 5.75 Hz < 10; v10 pushes the phone into SEVERE | `thermal_fps_v18.md` |
| 19 | P_vru3 persistence; U1 EKF lower-bound warning | NO-GO; the mirror is exact; U1 0.701 /min but recall 0.400 | `warn_rules_v19.md` |
| 20 | thermal_policy app_v11 (detector every 2nd frame at MODERATE+) | withdrawn before any run (breaks the 0.2 s lead-gap rule / EKF-h max gap) | protocol amendment_20 |
| 21 | U1 z in {0.25, 0.5, 0.75}, selected on KITTI dev 0004 / 0009 / 0013 | NO-GO: no z keeps recall within 0.02 of base on dev | `u1_z_dev_v21.md` |
| 22 | replay_prefetch (convert off the critical path) | withdrawn: already the default (replay_pipeline=on); the detector is the hot critical path | protocol amendment_22 |

## Demos
| Demo | File | Status |
|---|---|---|
| A73 A/B (G1: S0 / S7 / CLRNet PC) | `E:/week_runs/ab_g1/ab_g1.mp4` | done |
| KITTI (default vs U1, seq 0007 / 0016) | `E:/week_runs/demo_kitti/` + README | done |
| CARLA | — | **missing**: only an old lane smoke demo exists (`E:/FA26AI71_Quan/artifacts/lane/demo/smoke_carla_20261001_0145.mp4`); the current app has not been recorded on CARLA |

## Open before release
1. KITTI false warnings 1.637 > 1.0 /min. Rules tried in amendments 15, 17 and 19 did not reach it at recall >= 0.70. The remaining
   causes and their next step:
   - noisy TTC near the threshold: U1 with a smaller or time-varying z, selected on the unused KITTI sequences;
   - occluded / DontCare objects: scorer convention, not changed;
   - lead corridor;
   - rider + bicycle box split.
2. A73 under heat: the default drops below 10 Hz and loses the 560 s warning. Amendment 20 (app_v11) was withdrawn; a critical-path analysis comes next; then the
   4×20 min consecutive run on the final default.
3. G3 failed, so there is no default change and no video to review.
4. Release: branch release/fa26ai71-<date>, APK + sha to Drive ADAS/apk (read back the sha), PR to main without merge,
   DATA_LOCATIONS.md.
