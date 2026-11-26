# C1: 23 or 33 session groups in the A73 folds

## Answer

**23.** The two folds of the A73 plus dashcam evaluation pack have 23 session groups: 11 in fold A and 12 in fold B. All 597 labelled frames (298 in fold A, 299 in fold B) belong to these 23 groups. The "33" in `docs/reports/object/FA26AI71_Object_Report.md:69` is not produced by any split file or script that I could find. It first appears in a prose note dated 2026-10-23 and was copied from there.

Wording for the report: "23 session groups (10 A73 sessions and 13 dashcam video groups), 11 in fold A and 12 in fold B".

## Evidence for 23 (re-read on 2026-11-26)

| Source | What it says |
|---|---|
| `E:/FA26AI71_Quan/artifacts/lane/a73_drive_20261004/d4/human_pack_v1/folds.json` (sha256 `245b0d49beb0339eb3836aee1b967ea5bb66270c1ba379c560d42537b5e03010`, the file named in `D:/FA26AI71_d4/silver_v3/summary.json` under `inputs_sha256.folds`) | Key `A` is a list of 11 group ids, key `B` a list of 12. `frame_counts` A 298, B 299. `a73_counts` A 191, B 209. `dashcam_counts` A 107, B 90. |
| `D:/FA26AI71_d4/d4_pack_v1/pack_index.json` (key `folds`) | A: 11 ids (4 A73 sessions + 7 `dash:` groups). B: 12 ids (6 A73 sessions + 6 `dash:` groups). This is the file the training and the overlap check read. |
| `D:/FA26AI71_d4/evidence_pack_v1/local_quan/lane/a73_drive_20261004/d4/human_pack_v1/summary.json:2-6` | `totals`: `frames` 597, `boxes` 5123, `groups` 23 |
| `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-d/overlap_check.json` | `sessions_train` 11, `sessions_heldout` 12, `session_overlap` empty, `groups_match_pack_folds` true, verdict `no_overlap` (read by the K15 pass; not re-opened here, hash in `MANIFEST.json`) |
| `E:/wt_report/Phân chia/Integration_Triet_Khang/dataset/a73/a73_human_pack.py:340-342`, `:421` | Groups are built only from frames in the pack (`group_stats`), and `"groups": len(group_stats)` at `:421` gives the 23. A73 frames group by session folder; dashcam frames by `dashcam_group_ids(video numbers)`. |

Group ids in fold A: `20261004_092055`, `20261004_094055`, `20261004_124656`, `20261004_130656`, `dash:102-116`, `dash:175-180`, `dash:19-19`, `dash:212-212`, `dash:51-51`, `dash:79-83`, `dash:93-93`. Fold B: `20261004_082052`, `20261004_090054`, `20261004_100056`, `20261004_105903`, `20261004_111903`, `20261004_122655`, `dash:143-145`, `dash:206-206`, `dash:27-27`, `dash:36-44`, `dash:60-60`, `dash:72-72`.

## Where 33 appears

| Place | Text |
|---|---|
| `D:/FA26AI71_d4/vault_d4_final_note.md:18` (D4 note, 2026-10-23) | "Folds by 33 session groups" |
| `E:/wt_report/docs/reports/review2/Object_Review2_FA26AI71.md:83` | "fold chia theo 33 nhóm session (A73 theo session 20 phút, dashcam gộp VID cách nhau <= 5)" |
| `E:/wt_report/docs/reports/object/object_numbers.json:1869-1878` | id `a73_session_groups`, value 33, `provenance: "doc line"` (read from the Review 2 sentence, not from data) |
| `E:/wt_report/docs/reports/object/FA26AI71_Object_Report.md:69` | "(33 session groups)" |

## Why two numbers exist (what can be shown, and what cannot)

- The labelled pack (597 frames) touches 10 of the 15 recorded A73 sessions plus 13 dashcam groups = 23. The 6,064-frame automatic ("silver") pool is built with the same grouping function; `D:/FA26AI71_d4/silver_v3/frames.json` has 21 distinct `session_group` values (15 A73 sessions and 6 `dash:` groups; counted now). So a count over the whole drive is larger than a count over the labelled frames.
- I could not reproduce 33 from any file. The union of the two group lists (23 labelled and 21 silver) is not 33 by simple addition, and merging neighbouring dashcam groups would change it again; I did not work out which combination, if any, the note meant. Treat the origin of 33 as unconfirmed.
- For leakage the relevant fact is the fold definition: a model trained on fold A is tested on fold B and the other way round, and no group is in both folds (`overlap_check.json`, `session_overlap` empty).

## Files that still say 33 (not edited)

`E:/wt_report/docs/reports/object/FA26AI71_Object_Report.md:69`, `E:/wt_report/docs/reports/review2/Object_Review2_FA26AI71.md:83`, `E:/wt_report/docs/reports/object/object_numbers.json:1869-1878`. The Task 2 summary report named in the README (the "23" side) was not located by path; the only file I found that states 23 for the folds in prose is `docs/reports/review2/charts/cleaning_flowchart.json:17` (K15 pass).

## Places searched

`D:/FA26AI71_d4/` (all `*.json`, `*.md`, `*.txt`, `*.csv` for `33` near group or session), `E:/FA26AI71_Quan/artifacts/lane/a73_drive_20261004/d4/`, `E:/wt_report/docs/`, `E:/wt_report/Phân chia/Integration_Triet_Khang/` (`*.py`, `*.md`, `*.json`), `D:/FA26AI71_d4/silver_v3/summary.json`.
