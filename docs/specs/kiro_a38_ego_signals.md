# Kiro spec — amendment 38: ego speed / longitudinal acceleration per frame (KITTI OXTS + A73 LaneTeach)

Create TWO files only: `scripts/phone/ego_signals.py` and `tests/phone/test_ego_signals.py`. Do not touch any other file, do not
commit. Follow the style of existing `scripts/phone/*.py` (module docstring, argparse, typed helpers, pandas).

## KITTI
`kitti_ego(oxts_txt: Path, fps: float = 10.0) -> pd.DataFrame` columns `frame, video_ms, speed_mps, along_mps2`.
- One OXTS line per frame (space separated). Field indices (KITTI devkit): 8 = vf (forward velocity, m/s), 14 = af (forward
  acceleration, m/s²). speed_mps = vf, along_mps2 = af, video_ms = round(frame * 1000 / fps).
- Raise ValueError if a line has fewer than 15 fields.

## A73 LaneTeach segment
`a73_ego(seg_dir: Path) -> pd.DataFrame` columns `video_ms, speed_mps, along_mps2, along_src` sampled at 10 Hz on video_ms
(0, 100, 200, ... up to the last video_ms of frames.csv).
- gps.csv: `elapsed_ns,utc_ms,lat,lon,alt_m,h_acc_m,speed_mps,speed_acc_mps,bearing_deg,bearing_acc_deg,video_ms` (~1 Hz).
  speed_mps = linear interpolation of GPS speed on video_ms (rows with video_ms < 0 are kept for interpolation).
- imu.csv: `elapsed_ns,sensor,x,y,z`, sensor ∈ {accel, gyro}, ~50 Hz. Map elapsed_ns → video_ms with the linear fit
  elapsed_ns → video_ms from gps.csv rows (both columns present there); raise if fewer than 10 gps rows.
- Longitudinal axis (phone mount unknown): take accel rows, remove gravity with a 2.0 s centered moving mean per axis
  (a_dyn = a − mean_2s(a)), low-pass a_dyn with a 0.5 s centered moving mean, resample to the 1 Hz GPS times, and fit
  least squares `dv/dt_gps ≈ a_dyn · u` (no intercept) where dv/dt_gps = central difference of GPS speed. u = fitted 3-vector.
  Return `u` and the Pearson r of the fit via `a73_axis(seg_dir) -> tuple[np.ndarray, float]`.
- along_mps2 = (low-passed a_dyn · u) resampled to the 10 Hz grid; along_src = "imu". If r < 0.6 fall back to the GPS speed
  derivative (central difference, then interpolated) and set along_src = "gps".

## CLI
`python scripts/phone/ego_signals.py kitti --oxts-dir DIR --seqs 0000,0001 --out OUTDIR` → `OUTDIR/kitti_<seq>.csv`
`python scripts/phone/ego_signals.py a73 --seg DIR [--seg DIR ...] --out OUTDIR` → `OUTDIR/a73_<segid>.csv` and prints
`<segid> r=<r> src=<along_src> u=<u>` per segment.

## Tests (pytest, synthetic data in tmp_path, no real files)
- kitti_ego: 3 synthetic lines with known vf/af → exact columns; short line → ValueError.
- a73_axis: synthetic IMU where the true longitudinal axis is y (accel y = 9.81·sinθ const + a_long(t), x,z = gravity parts +
  noise σ 0.05), GPS speed = integral of a_long at 1 Hz → fitted u ≈ ±(0,1,0) direction (|cos| > 0.95) and r > 0.9.
- a73_ego: grid is 10 Hz, speed interpolation exact at GPS times, fallback to "gps" when IMU is pure noise.

Reply with the functions created and the pytest output.
