# Kiro spec — amendment 40: optional FCW onset suppressors in the warning replay (S2–S5)

Files: modify `scripts/phone/warn_rules_replay.py`; create `tests/phone/test_warn_suppress.py`. Nothing else; do not commit.
HARD RULE: with no new flag given, every output file must be byte-identical to the current script (same variants, same rows).

## Ego input
New optional CLI arg `--ego-dir DIR`: per-run ego CSV produced by `scripts/phone/ego_signals.py` (columns
`video_ms,speed_mps,along_mps2[,along_src]`, 10 Hz). Mapping run → file: KITTI runs (headless.json video `kitti_<seq>.mp4`) →
`DIR/kitti_<seq>.csv`; A73 runs (run label or video containing `LaneTeach_<id>` / `T_<id>`) → `DIR/a73_<id>.csv`. Ego value at a
row = nearest ego sample by video_ms (tolerance 150 ms, else NaN). Missing ego file while a flag needs it → raise.

## Suppressors (applied only to LEAD rows, after `gate_lead`, inside `mirror`; new kwarg `suppress: dict | None = None`)
Track state is per track_id. "Onset" = lead row level goes 0 → >= 1 compared with the previous lead row of the same track.
- `S2 v_min_kmh=X`: if ego speed_mps*3.6 < X → level 0 (NaN speed → no suppression).
- `S3 a_thr=A, d0=D`: closing v = r * z (r = EKF rate as already computed, z = v2m_m); a_req = v² / (2 * max(range_m − D, 0.5));
  if a_req < A → level 0. Missing range → level 0 (same as stage_gate).
- `S4 a_brake=B`: if ego along_mps2 <= −B AND the previous lead row of this track had level 0 → level 0 (blocks a NEW onset
  while the driver brakes; an ongoing warning is not cut). NaN accel → no suppression.
- `S5 tau=T, t_loom=L`: keep per-track history of (t, r, z). Allow level >= 1 only if r >= T at every sample of the last L seconds
  of that track (at least 2 samples) AND the least-squares slope dz/dt over the same window is < 0 (range closing). Else level 0.
CLI: `--suppress "S2:v_min_kmh=20;S3:a_thr=3,d0=2"` (any subset, `;`-separated, parsed into the dict). The output folder name
gets a suffix `_S2v20_S3a3d2` (built from the spec string) so runs never overwrite the baseline folder.

## Tests (pytest, synthetic tracks DataFrames, no files except tmp_path)
- No suppress → mirror output identical to calling the old path (assert arrays equal) on a synthetic 3-track run.
- S2: speed 10 km/h with v_min 20 → all lead levels 0; speed 40 → unchanged.
- S3: v = 10 m/s, range 50 m, d0 2 → a_req 1.04 → suppressed at a_thr 2, kept at a_thr 1.
- S4: braking −3 m/s² before onset → onset blocked; braking starting after onset → warning kept.
- S5: monotone closing (r 0.5, z decreasing) for 1 s with L 0.5 → kept; z increasing → suppressed; r dips below tau → suppressed.
- CLI parsing of the suppress string and the folder suffix.
Run: `wsl /home/admin_mugen/adas_exp/.venv/bin/python -m pytest tests/phone/test_warn_suppress.py tests/phone -q -k "warn"`
from /mnt/e/wt_app_test, plus any existing warn_rules_replay tests — all green.

Reply with the diff summary (line numbers) and pytest output.
