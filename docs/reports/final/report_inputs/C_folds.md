# C1: 23 or 33 session groups for the A73 folds

## Answer

**23.** The two folds of the A73 / dashcam evaluation pack contain 23 session groups: 11 in fold A and 12 in fold B. All 597 labelled frames (298 in fold A, 299 in fold B) belong to these 23 groups. The "33" in `docs/reports/object/FA26AI71_Object_Report.md:69` is not produced by any split script, CSV or JSON that I could find. It is a number typed into a prose note on 2026-10-23 and copied from there.

Use in the report: "23 session groups (10 A73 sessions and 13 dashcam video runs), 11 in fold A and 12 in fold B".

## Evidence for 23

| Source | What it says |
|---|---|
| `D:/FA26AI71_d4/d4_pack_v1/pack_index.json:3-31` | Key `folds`: fold A has 11 group ids (4 A73 sessions, 7 `dash:` runs), fold B has 12 (6 A73 sessions, 6 `dash:` runs). This is the file the training and the overlap check read. |
| `C_folds/overlap_check.json` (copy of `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-d/overlap_check.json`) | `sessions_train` lists 11 groups, `sessions_heldout` lists 12, `session_overlap` is empty, `groups_match_pack_folds` is true, `verdict` is `no_overlap`, `n_train_frames` 298, `n_heldout_frames` 299. |
| `D:/FA26AI71_d4/evidence_pack_v1/local_quan/lane/a73_drive_20261004/d4/human_pack_v1/summary.json:2-6` | `totals`: `frames` 597, `boxes` 5123, `groups` 23. Output of `a73_human_pack.py`. |
| `Phân chia/Integration_Triet_Khang/dataset/a73/a73_human_pack.py:340-358` and `:421` | The groups are built only from frames that exist in the pack: an A73 frame's group is its session folder (first path component), a dashcam frame's group is `dashcam_group_ids(video numbers)` (`:44-65`, video numbers closer than 6 share a group). `group_stats` therefore holds only groups with at least one labelled frame, and `"groups": len(group_stats)` (`:421`) is the 23. `assign_folds` balances the two folds by frame count with the A73 share within 10 points. |
| `docs/reports/review2/charts/cleaning_flowchart.json:17` and `cleaning_flowchart.py:27` | Review 2 flow chart: "2 fold theo 23 nhóm session, fold A 298 · fold B 299 frame". |

The group ids in fold A: `20261004_092055`, `20261004_094055`, `20261004_124656`, `20261004_130656`, `dash:102-116`, `dash:175-180`, `dash:19-19`, `dash:212-212`, `dash:51-51`, `dash:79-83`, `dash:93-93`. Fold B: `20261004_082052`, `20261004_090054`, `20261004_100056`, `20261004_105903`, `20261004_111903`, `20261004_122655`, `dash:143-145`, `dash:206-206`, `dash:27-27`, `dash:36-44`, `dash:60-60`, `dash:72-72`.

## Where 33 appears

| Place | Text |
|---|---|
| `D:/FA26AI71_d4/vault_d4_final_note.md:18` (D4 note, dated 2026-10-23) | "Folds by 33 session groups" |
| `docs/reports/review2/Object_Review2_FA26AI71.md:83` | "fold chia theo **33 nhóm session** (A73 theo session 20 phút, dashcam gộp VID cách nhau ≤ 5)" |
| `docs/reports/object/object_numbers.json:1869-1878` | id `a73_session_groups`, value 33, `provenance: "doc line"` (the number was read from the Review 2 sentence, not from data) |
| `docs/reports/object/FA26AI71_Object_Report.md:69` | "(33 session groups)" |

## Difference between the two numbers

Groups defined and groups with labelled frames differ. The A73 drive has 15 recorded sessions of 20 minutes (`docs/reports/task2/Task2_Report_charts/ch5_assets/lane_events/lane_events_protocol_v1.json`, `data.dev_sessions` 4 + `data.test_sessions` 11). Only 10 of them have frames in the labelled pack. The five without labelled frames are `20261004_084053`, `_102057`, `_113904`, `_120654`, `_132657`. The grouping rule is the same function for the labelled frames and for the 6,064-frame silver pool (`a73_silver_v3.py:310-330`, `session_groups`: "same group key as a73_human_pack"), so a count over the whole drive is larger than a count over the 597 labelled frames.

I could not reproduce 33 from any file. If 33 is the number of groups over the whole drive, it would be 15 A73 sessions plus 18 dashcam groups, but no file I searched lists 18 dashcam groups, so treat that as an unconfirmed guess. The sentence that matters for leakage ("a model trained on fold A is tested on fold B and vice versa, no group in both") is supported by the 23-group fold definition and by `overlap_check.json`.

## Searched (for the origin of 33)

`D:/FA26AI71_d4/` (all `*.json`, `*.md`, `*.txt`, `*.csv` for `groups: 33`, `33 session groups`), `E:/wt_report/docs/` (same patterns), `Phân chia/Integration_Triet_Khang/` (`*.py`, `*.md`, `*.json`, pattern "33" near "group / session / nhóm"), `D:/FA26AI71_d4/silver_v3/summary.json` (lists the folds file path and sha256 only, no group count). No split CSV or script prints 33.

## Files in the report that still say 33 (not edited here)

`docs/reports/object/FA26AI71_Object_Report.md:69`, `docs/reports/review2/Object_Review2_FA26AI71.md:83`, `docs/reports/object/object_numbers.json:1869-1878`. The only text I found that already says 23 for the folds is `docs/reports/review2/charts/cleaning_flowchart.json:17` (and its `.py`); the Task 2 summary report named in the brief was not located by this search.
