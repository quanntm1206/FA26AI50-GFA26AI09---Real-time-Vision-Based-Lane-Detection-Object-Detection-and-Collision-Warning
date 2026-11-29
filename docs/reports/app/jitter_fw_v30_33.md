# Box jitter + false warnings (amendments 30–33)

Owner plan 2026-11-22: (T1) does ByteTrack's Kalman filter bring the phone's box jitter to the PC level; (T2) the best way to reduce
jitter, with distillation if needed; (T3) reduce false warnings in a way that works together with it.

Every amendment was registered before its numbers. The selection set is KITTI dev 0004 / 0009 / 0013 plus CARLA (capture_fcw_v1,
51 episodes; capture_fa_v1, 20 episodes / 30 min). The 16 KITTI clips are used once, for confirmation.

## Data
- **CARLA clips.** `scripts/phone/carla_replay_prepare.py` turns the 71 episodes into 10 fps replay clips (CRF 18,
  `E:/adastest_data/carla_replay`). Scored with `scripts/phone/carla_replay_score.py` (tests in `tests/phone/test_carla_replay_score.py`):
  - false onset: warned while there is no GT TTC < 3 s;
  - timely: the first warning comes at GT TTC >= 2 s;
  - recall: per frame, with GT TTC <= 2.7 s as positive.
- **CARLA phone run.** Default config, on battery. 27 episodes first returned 0 frames because the phone hit SEVERE and inference
  paused (thermal.csv). They were rerun in chunks of 7, each starting at thermal 0 (`amend30_carla_r2`), so all 71 are complete.
- **Default on CARLA:**

  | set | false warnings | recall (frames) | timely | missed |
  |---|---|---|---|---|
  | FA | 2 onsets / 30 min (0.067 /min) | — | — | — |
  | FCW | 0 | 0.474 | 2 / 51 | 0 |

  CARLA's false warnings are low, but warnings are late.

## T1: `bt_k` on the phone (amendment 31)
- Box jitter, same metric for every source (`scripts/phone/box_jitter.py`, MAD of the height residual against a 7-frame line):
  - 16 clips: **0.514 px**, vs PC-logged 0.528 and phone raw 0.745;
  - dev: 0.716, vs raw 0.983.
- **Kalman boxes bring the phone to the PC level.**

| | false /min | R | missed |
|---|---|---|---|
| 16 clips, lead app | 0.818 | 0.679 | 2 |
| 16 clips, geo_hold | 0.935 | 0.789 | 1 |
| dev, lead app | 3.294 | — | — |
| dev, geo_hold | 4.118 | — | — |

- Phone results match the offline replay: exactly for geo_hold; lead app is within 0.12.

## T2: jitter methods (amendment 32), phone detections replayed through the app mirror
Results on dev, and the registered constraints (TTC MAE <= M0 + 0.05, delay p90 <= M0 + 0.2, R >= M0 − 0.02):

| method | jitter | TTC MAE | delay p90 | R | false /min |
|---|---|---|---|---|---|
| M0 raw | 0.983 | 0.518 | 0.25 | 0.647 | 2.471 |
| M1 Kalman | 0.716 | 0.535 | 0.20 | 0.667 | 4.118 |
| M3 1-Euro (HUD params) | **0.524** | 0.610 ✗ | 0.30 | 0.576 ✗ | 1.235 |
| M4 Kalman + sigma_e 0.72 | 0.716 | 0.553 | 0.15 | 0.758 | 4.118 |

Raw detector jitter on dev:
- D1 teacher: 0.722;
- D-d (pt): 0.968;
- D-d (app path): 0.996.

D1 / D-d = 0.746, so the first distillation condition (<= 0.8) is met.

## T3: smoothing × warning rule (amendment 33)
- Grid: 8 smoothings × 6 rules (`scripts/phone/t3_grid.py`), on dev and CARLA. Results: `E:/week_runs/t3full/grid.json`.
- **Every 1-Euro variant fails on CARLA:** timely drops to 1 / 51 vs 2 / 51 for the base. Smoothing delays the warning.
- Passing on both sets, lowest pooled false warnings (0.142 /min), tied:

| combination | dev false /min | dev R | CARLA timely |
|---|---|---|---|
| M0 + VRU range gate 15 m | 1.647 | 0.647 | 2 / 51 |
| M4 + VRU range gate 15 m | 1.647 | 0.758 | 4 / 51 |

- The tie goes to fewer components, so **M0 + VRU <= 15 m** is selected.
- **Confirmation on the 16 clips, once: FAIL.**
  - False warnings 1.520 /min: −7 %; the gate needs <= 1.0 or −25 %.
  - Recall 0.682 < 0.70.
  - Two gates fail, so 12c does not apply.
  - The remaining causes are 6 no_gt car onsets (occluded / DontCare), 3 near-threshold and 3 far.

## Conclusion
- Kalman boxes solve the jitter (phone = PC) but do not reduce false warnings across sets.
- Output smoothing (1-Euro) cuts false warnings but delays true warnings on CARLA.
- The VRU range gate helps on dev / CARLA but not enough on the 16 clips.
- **Both distillation conditions are now met:**
  - D1 raw jitter is <= 0.8 × D-d's;
  - the best filter combination fails the T3 confirmation.
- Distillation (amendment 32b: Localization Distillation from D1 plus a temporal-consistency term on a73_10hz frame pairs; gates:
  BDD val mAP50 >= 0.5726, TFLite deviation <= 0.005, raw jitter −20 %) is proposed to the owner. It costs about 10–15 h of GPU.
