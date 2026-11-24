# Kiro spec — amendment 58 steps 3-4: openpilot v0.11.2 offline runner + S10 replay suppressor

Read `docs/reports/app/app_fps_protocol_v1.json` -> `amendment_58` (incl. `openpilot_code_facts`) first. openpilot source (read
only, do not modify, do not import its C/tinygrad parts): `E:/ext/openpilot` (tag v0.11.2). Do not commit. D: read only;
outputs under `E:/week_runs/a58/`.

## A. `scripts/oprun/op_offline.py` (+ `scripts/oprun/__init__.py`, tests in `tests/oprun/`)
Mirror of `openpilot/selfdrive/modeld/modeld.py` for offline video, using ONNX Runtime (GPU if available) on
`openpilot/selfdrive/modeld/models/driving_supercombo.onnx`. Read the onnx input / output names and shapes first and cite
modeld.py / parse_model_outputs.py / fill_model_msg.py / constants.py / common/transformations lines for every step:
- Frames: 20 Hz (model rate), from mp4 (A73 1920x1080 ~30 fps -> nearest frame every 50 ms) or comma2k19 (its own frame rate,
  see `E:/datasets/comma2k19` layout and the existing `E:/week_runs/c2k` scripts).
- Warp: `common/transformations` `get_warp_matrix(device_from_calib_euler, intrinsics, big)` reimplemented or imported as pure
  numpy (copy only the pure-python math, cite file:line); apply with cv2.warpPerspective to the model input size, convert to
  the YUV420 6-channel layout the onnx expects (two consecutive frames as the model's frame stacking requires — read modeld /
  the warp pickle metadata to get the exact layout; document it).
- A73: intrinsics fx = fy = 1278.3 px (amendment 52), principal point (960, 540); device_from_calib_euler from
  `E:/week_runs/calib_a73.json` per segment (pitch from v0 vs the principal point, yaw from cx; roll 0) — derive with the
  openpilot sign conventions, unit-test on a synthetic point. The SAME frame feeds `img` and `big_img` (disclosed).
- comma2k19: the EON/older camera intrinsics openpilot used for that device (find them in common/transformations or the
  dataset), calibration from the segment's logged liveCalibration rpy if present, else 0.
- Recurrent inputs: features buffer / state pairs exactly as modeld (`state_pairs`, `next_*` outputs); desire = zeros (no
  lane-change pulse); traffic_convention = [1, 0] (right-hand traffic, LHD) for A73 and comma2k19.
- Outputs per frame -> `<out>/<run>.csv`: t_s, lead x/y/v/a + prob (first lead, t=0 slot), meta HARD_BRAKE_3/4/5 probs, and
  `hardBrakePredicted` computed EXACTLY as fill_model_msg.py:141-148 (5-slot rolling buffers vs FCW_THRESHOLDS_5MS2 / 3MS2);
  fcw = hardBrakePredicted (brakePressed taken False); onsets = rising edges -> `<out>/<run>_onsets.csv`.
- Tests (synthetic): warp of a known point, YUV packing shape/order, hardBrakePredicted buffer logic (sequence of probs ->
  expected rising edge), onset extraction.

## B. Port check on comma2k19
Run on all 188 segments of `E:/datasets/comma2k19` used in `E:/week_runs/c2k` (index there). Compare openpilot lead x with the
logged radar lead (same matching as amendment 42/44 scripts) -> median |dx| and fraction within 20 % at 10-60 m; report
openpilot FCW onsets / h and how many coincide with the 4 hard-brake events (`E:/week_runs/c2k/hard_brake_events.json`) and
with radar-true onsets (amendment 42 definition). Write `E:/week_runs/a58/c2k_summary.json`. If median lead error > 30 %,
STOP and report (likely a warp / intrinsics bug) before anything else.

## C. S10 suppressor in `scripts/phone/warn_rules_replay.py`
Add `S10:p=<P>,hw=<HW>` to `--suppress` (same lifecycle as S9: blocks a NEW lead onset, the lead may re-fire later): block when
the lead class is car/truck/bus/van AND median over the lead track rows in the last 1.0 s (>= 3 rows) of a per-row P(front)
>= p AND Xmed_1s < -hw (calibrated lateral as S9, `--calib`). P(front) comes from a precomputed per-row file
`--view-probs DIR` (`<run>/view_probs.csv`: video_ms, track_id, p_front) produced by a new `scripts/phone/view_probs.py` that
crops every 4-wheel row from the run video (as `E:/week_runs/a51b_eval.py` does: 10 % pad, 96x96) and runs the amendment 51b
classifier `E:/week_runs/a51/view_cls/view_mnv3s.pt` (timm mobilenetv3_small_100, class 1 = front). Defaults unchanged when
S10 is not requested (byte-identical outputs, test). Tests: synthetic rows -> block / no block / re-fire.

Run A on the 11 A73 test segments ONLY AFTER B passes (video `E:/A73_raw/drive_20261004/raw/Movies/LaneTeach/LaneTeach_<seg>.mp4`,
segments from `E:/week_runs/t_segments.txt` minus 090054 / 094055 / 100056 / 122655) -> `E:/week_runs/a58/op_a73/`.
Run view_probs on the same 11 group-T runs (`E:/week_runs/tier2/T/T_<seg>`) -> `E:/week_runs/a58/view_probs/`.

Reply with diff summary, pytest counts, the onnx input/output spec you found, B numbers, A run counts, wall times.
