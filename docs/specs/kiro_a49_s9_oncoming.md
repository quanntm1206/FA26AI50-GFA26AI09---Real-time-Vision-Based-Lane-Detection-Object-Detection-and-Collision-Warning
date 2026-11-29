# Kiro spec — amendment 49: S9 oncoming-left onset gate in the warning replay

Modify `scripts/phone/warn_rules_replay.py` and `tests/phone/test_warn_suppress.py` only. Do not commit.
No `--suppress` ⇒ output byte-identical (existing test must stay green).

## Calibration input
New CLI arg `--calib FILE` (JSON). Either one object `{"cx": .., "v0": .., "H": ..}` applied to every run, or a map
`{"<segment id or run folder name>": {"cx", "v0", "H"}, ...}` matched like the ego file (A73 id `YYYYMMDD_HHMMSS`, KITTI
`kitti_<seq>`, comma `c<3 digits>`; fall back to key `"default"`). S9 without a calibration for a run → raise.

## S9 (same machinery as S2–S6: lead rows only, after gate_lead, blocks NEW onsets only)
`S9:m=M,hw=HW` (also `win=1.0`, `min_rows=3` optional, defaults 1.0 s and 3).
Per track keep its rows of the last `win` seconds (all rows of that track, not only lead rows): time t (video_ms/1000),
range_m, X = (u - cx) * H / (y2 - v0) with u = (x1+x2)/2 (skip X when y2 <= v0 + 2).
At a lead row that would be a new onset (previous lead row of this track level 0 → this one >= 1):
- closing = -(least-squares slope of range_m vs t over the window rows with finite range), needs >= min_rows;
- Xmed = median of finite X over the window, needs >= min_rows;
- ego speed v from the ego csv (as S2/S4; NaN → no block);
- block (level 0) if closing > v + M AND Xmed < -HW.
Folder suffix e.g. `_S9m9hw1.0`.

## Tests (synthetic)
- oncoming: track 3 m left, range dropping 20 m/s, ego 8 m/s → onset blocked with m=9, hw=1.0.
- same track on the right (+3 m) → kept; same-direction lead closing 5 m/s at ego 8 m/s, X = -3 → kept.
- fewer than 3 rows → kept; missing calib → error; calib map lookup by A73 id / default.
- no flag → identical output.
Run: `wsl /home/admin_mugen/adas_exp/.venv/bin/python -m pytest tests/phone/test_warn_suppress.py tests/phone/test_warn_rules_replay.py -q`
(from /mnt/e/wt_app_test). Reply with diff summary + pytest output.
