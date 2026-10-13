# On-device self-calibration (Kotlin port plan)

Research prototype parity with `adas_baselines.calib`. **Never claims surveyed calibration.**

## Goal

Run the same lane-geometry + IMU fit and cross-cue validation on the phone after a dashcam mount, then show **Calibrated** only when holdout-style gates pass.

## Frames to collect

1. **Straight, steady expressway** (speed > ~30 km/h preferred; IMU roll uses speed > 3 m/s).
2. Both ego lane boundaries with confidence ≥ 0.5 (CLRNet / on-device lane model).
3. ≥ ~60 straight frames for pitch/yaw/height (offline used dozens to hundreds).
4. Vehicle tracks (car/truck/bus), box height ≥ 40 px, not truncated, size-prior range 8–60 m — need **n ≥ 300** for V1 (may span multiple drives on the same mount).
5. IMU gravity/accel stream aligned with `frames` speed.

**Mounts:** treat remount as a new calibration (A73 note: remount ~10:59). Do not reuse extrinsics across mounts.

## Compute budget (order of magnitude)

| Stage | Work | Budget |
|---|---|---|
| Pitch search | ~50–90 pitch candidates × project ~40 pts/side | < 5 ms/frame on mid phone if vectorised; session median over 60 frames ≪ 1 s |
| Yaw | 1 polyfit of centre line / frame | negligible |
| Roll | median `atan2(ax, az)` while speed > 3 | negligible |
| Height | median width 10–20 m, scale `h0` | negligible |
| V1 | per-track ground contact + `ln` ratio | < 1 ms/track |
| Plots | optional offline only | skip on-device |

Keep session fit on a background thread; do not block preview.

## UI flow

1. **Mount check** — user confirms windshield mount; show “Drive straight on a 3.75 m lane road”.
2. **Collect** — progress: straight frames / target; IMU samples with speed > 3.
3. **Fit** — compute pitch, yaw, roll, height; show numbers + “not surveyed”.
4. **Validate** — accumulate V1 pairs; evaluate V2/V3 on a held-out slice of the same mount (time-split or second drive).
5. **Decision** — show **Calibrated** only if V1 ∧ V2 ∧ V3 pass on the holdout split. Method string:

   `self-calibrated (lane geometry + IMU) and cross-cue validated (size-prior vs ground-contact), not surveyed`

6. If gates fail — keep `calibration_valid=false`, prompt for more straight driving or remount check.

## When to show “Calibrated”

- `calibration_valid == true` **only** after holdout V1+V2+V3.
- Dev/fit portion alone never flips the badge.
- Remount clears calibration.

## Kotlin mapping (no code here)

| Python | Kotlin sketch |
|---|---|
| `fit_pitch_yaw` | `SelfCalib.fitPitchYaw(laneFrames, profile)` |
| `fit_roll` | `SelfCalib.fitRoll(imuRows)` |
| `fit_height` | `SelfCalib.fitHeight(laneFrames, profile, prior=3.75f)` |
| `validate_calibration` | `SelfCalibValidator.validate(...)` reading `self_calib_validation_v1.json` from assets |
| `CameraProfile` + projection | reuse existing intrusion / ground-projection port (same rotation as `_rotation_matrix`) |

Ship gates JSON as an asset; do not hard-code thresholds in UI.
