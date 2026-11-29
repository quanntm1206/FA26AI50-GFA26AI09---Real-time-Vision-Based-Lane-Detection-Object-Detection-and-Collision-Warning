# Amendment 16 (G1): interactive default = S0

Registered in `app_fps_protocol_v1.json` amendment_16 (commit 2626ebe), before any G1 run.

## Question
When the app opens without extras, it should run the TTC stack that every A73 ABBA since amendment 9 measured. Until now the
interactive defaults were `RunConfig` range `app` / ttc `app` and `FpsConfig.ttcGate` `off`.
- A = S0 = F16 queue base + range v2m, ttc ekf_h, ttc_gate on40
- B = S7 = S0 + lane_every 3

Both arms had `gps_csv clips/gps_clip20.csv` and `lane_model ufldv2s800_a13d2_htp`.

## Phone ABBA (A73, battery only, 20 min each, clip 130656, order B1, A1, A2, B2 as amendment 10 asked)
Scored with `D:/FA26AI71_d4/out/amend12/score_abba.ps1 -Name G1` (labels a12). Runs are in `E:/adastest_data/runs/amend12_G1/`.

| pos | frame Hz | det Hz | lane Hz | lead_agree | TTC MAE s | false | real | G3 | G4 | top gap px | power mW | batt max C | worst thermal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 12.64 | 6.11 | 3.42 | 0.767 | 0.831 | 0 | 1 | 0.943 | 6.64 | 5.3 | 3038 | 34.4 | LIGHT |
| B1 | 13.46 | 6.39 | 4.49 | 0.765 | 0.823 | 0 | 1 | 0.921 | 6.65 | 5.3 | 3278 | 34.1 | LIGHT |
| B2 | 12.04 | 5.80 | 4.01 | 0.769 | 0.906 | 0 | 1 | 0.923 | 5.89 | 5.3 | 3143 | 35.2 | LIGHT |
| A2 | 12.20 | 5.86 | 3.33 | 0.762 | 0.874 | 0 | 1 | 0.951 | 6.36 | 5.3 | 2970 | 34.7 | LIGHT |

Warning onsets:
- A1: 492.3, 503.7, 504.5 (unlabelled); 560.6, 561.2 (real)
- A2: 560.0, 560.8, 561.6 (real)
- B1: 490.9 (unlabelled); 560.8 (real)
- B2: 560.4, 561.4 (real)

## Gate (amendment 10 rules, verbatim, B vs A)
All conditions hold except one: G3 >= A - 0.02 fails.
- B mean G3 = 0.922; A mean = 0.947; difference −0.025.
- Under amendment 12c this is PASS_conditional: exactly one gate fails, and 0.922 >= 0.95 x 0.947 = 0.900.
- Failure mode: running the lane model every 3rd frame instead of on the speed schedule lowers lane agreement with CLRNet-R18.
  - B does produce more lane outputs (lane Hz 4.25 vs 3.37), but each one is staler at the frame where G3 is scored.
  - Frame rate gains only 0.33 Hz (12.75 vs 12.42).

## Decision
The owner watched the A/B video on 2026-11-22 and chose **A = S0**. The video has three panels (A, B, CLRNet PC), segments
330–390, 480–510 and 550–580 s, file `E:/week_runs/ab_g1/ab_g1.mp4`.

Commit cc90dc9 sets the defaults:

| Setting | Value |
|---|---|
| `AppDefaults.RANGE` | v2m |
| `AppDefaults.TTC` | ekf_h |
| `AppDefaults.TTC_GATE` | on40 (in `interactiveFps()`) |
| `lane_every` | unchanged (speed) |

The settings-dialog keys are now `range_estimator_a16` / `ttc_filter_a16`, so a dialog save from before cannot mask the new default.
Headless defaults are unchanged: range / ttc `app`, ttc_gate `off`.

Rollback: set range / ttc to `app` in the settings dialog, or revert cc90dc9.

## Done check
- Gradle `testAdastestDebugUnitTest`: 619 tests, 0 failures. This includes `AppDefaultsTest.interactiveStackIsS0`.
- Smoke test on the A73: adastest debug APK, opened with no extras, camera mode for 12 s. `run.json` (20261122_104949) shows:
  - `run_config.range` v2m, `run_config.ttc` ekf_h
  - `interactive.fps.ttc_gate` on40, `lane_every` speed, `det_schedule` adaptive
  - `lane_model` ufldv2s800_a13d2_htp, `thermal_policy` app_v9
  - `headless` null

  The `interactive` block in run.json was added in commit 41fa78a.
- Phone KITTI, 16 clips, on the new default (tag G1def_): see the next section.

## Phone KITTI on the default
Run 2026-11-22 10:50–11:02 on battery: 16 clips, 0 failed runs. The extras were the same as the new interactive stack (range v2m,
ttc ekf_h, ttc_gate on40, det 544x960_fp16_dd).
- Runs: `E:/adastest_data/runs/amend16_kitti/G1def_/B`
- Scored with `kitti_replay_score.py` (dtt `D:/FA26AI71_pipe/Distance_TTC_v2`)
- Result file: `D:/FA26AI71_d4/out/amend16/kitti_phone_default.json`

| | D15on40_ (amend 15) | G1def_ (new default) |
|---|---|---|
| AbsRel | — | 0.0905 |
| TTC MAE s | 0.628 | 0.628 |
| FCW precision | 0.517 | 0.510 |
| FCW recall | 0.709 | 0.709 |
| false warnings /min | 1.64 | 1.637 |
| missed FCW events | 2 / 10 | 2 / 10 |

This reproduces D15on40, so the done check holds. The precision gap (0.517 vs 0.510) comes from 153 vs ~151 predicted positive
frames, i.e. run-to-run detector timing. The final KPI of at most 1.0 false warnings per minute is still open.
