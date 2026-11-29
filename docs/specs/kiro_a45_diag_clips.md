# Kiro spec — amendment 45 step 1: diagnostic overlay for onset clips (`--diag`)

Modify `scripts/phone/a73_label_onsets.py` and `tests/phone/test_a73_label_onsets.py` only. Do not commit.
Without `--diag` the output must be unchanged (same clips/labels as now).

## New flag `--diag`
Needs, per segment, the phone run folder (the run folder that the variant points to, or `--lanes-run NAME` = which variant's run
folders to read `lanes.csv` / full `tracks.csv` from; default the first variant). On every clip frame draw, in addition to the
current lead box/tag:
1. **Lanes** from `lanes.csv` of the run: columns `seq,video_ms,img_w,img_h,n_lanes,lanes,vp_x,vp_y`; `lanes` = lanes separated by
   `|`, each lane `x:y;x:y;...` in source pixels (img_w x img_h). Use the lanes row with the largest video_ms <= frame time
   (lanes run slower than frames). Draw each lane as a yellow polyline (scaled like the boxes, `ow / W`), thickness 2. Draw the
   vanishing point (vp_x, vp_y) as a small cyan cross.
2. **All tracks** of the nearest tracks.csv frame (|dt| <= 100 ms): grey thin box (1 px) for non-lead rows with
   `track_id` text in small font; the lead keeps its green/red box.
3. **Lead info line** (second text line under the existing one): `id=<track_id> age=<s> cls=<cls> rng=<m> lanes=<n_lanes>`,
   age = time since the first row of that track_id in the run (s, 1 decimal).
Also write `OUT/diag_features.csv`: one row per onset with `onset_id, lead_track_id, lead_age_s, lead_cls, lead_range_m,
lead_ttc_s (from the variant row that fired), closing_mps (= range / ttc if ttc > 0), ego_speed_mps, closing_minus_ego,
n_lanes_at_onset, lead_box_cx, lead_box_w, lead_ids_1p5s (distinct lead track ids over the previous 1.5 s)`.

## Tests (synthetic)
- lanes parse: 2 lanes string -> 2 polylines with the right points; row selection uses the last lanes row <= t.
- `--diag` adds features csv with the listed columns; age computed from the first row of the track.
- without `--diag` labels.csv / clips identical to before (compare to a run without the flag on the synthetic data).
Run `wsl /home/admin_mugen/adas_exp/.venv/bin/python -m pytest tests/phone/test_a73_label_onsets.py -q` (from /mnt/e/wt_app_test).

Reply with the diff summary and pytest output.
