# E_new_results: results added after release/fa26ai71-20261104

Inputs for `C:\Users\Admin\Desktop\TASK 3\Capstone_Report_FA26AI71.docx`. English, short sentences. Numbers come from JSON files only. Each number is cited as file plus key path.

## What is new since release/fa26ai71-20261104

1. **App speed campaign on the A73** (registered 2026-11-11, amendments up to 2026-11-14). 40 valid runs. T10 (warn rate >= 10 in minutes 5-20) is met by F11, F12, F12L and F13. T15 (>= 15 FPS in minutes 0-5) is met by no variant with 3 runs. Best: F13, 14.44 FPS.
   The app default is now F13 (commit `1bf02b9`, from the task spec; verify with `git log`).
2. **Phone models vs PC teachers** (registered 2026-11-14). Fidelity to a PC teacher for object, lane and range, and a split of the phone error into capacity, quantization / runtime, A73 domain and class / distance.
   The A73 numbers are fidelity to a teacher, not accuracy.
3. **A73 adaptation experiment** (registered 2026-11-17). Protocol only. No results yet.

## Where each item goes in the report

| Report chapter | Content | File here |
|---|---|---|
| IV.4.6 Phone models | Detector, lane and range models on the phone: size, parameters, latency, accuracy vs the PC teacher. Suggested paragraphs 1-3. | `phone_vs_teacher.md` |
| V.1.1 Models per deployment | PC stack and phone stack side by side (table "Models compared" and the size / speed table). Phone stack of the F13 build: yolo11n D-b 544x960 fp16 on LiteRT GPU, UFLDv2 student QDQ on the Hexagon HTP, range = app. The lever ladder F0 to F13 shows how the phone stack was built. | `phone_vs_teacher.md`, `app_fps.md` |
| VI.1.5 Speed | T10 / T15 table, amendments 2 and 3, default-change rule, winner F13, conclusion block. Suggested paragraphs 1-5. | `app_fps.md` |
| VI.1.7 Error analysis | Error split table and cautions, per-class and per-distance numbers, "not measured" list. Suggested paragraphs 1-5. | `phone_vs_teacher.md` |
| VII.3 Limitations / future work | Open items below, the A73 adaptation protocol, F14 / T15 not reached. | `a73_adapt.md`, this file |

## Files in this folder

| File | Status |
|---|---|
| `README.md` | this file |
| `app_fps.md` | written |
| `phone_vs_teacher.md` | written |
| `a73_adapt.md` | written, results section "pending" |
| `app_fps_protocol_v1.json` | copied from `E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json` |
| `phone_vs_teacher_v1.json` | copied from `E:/wt_eval/docs/reports/app/phone_vs_teacher_v1.json` |
| `app_fps_v1.json` | **pending copy** |
| `phone_vs_teacher_v1_report.json` | **pending copy** |
| `phone_vs_pc_models.json` | **pending copy** |
| `phone_vs_teacher_v1.png`, `phone_vs_pc_models.png` | **pending copy** (binary) |

## Pending copies

The task allowed only file creation and edits, with no commands. The three large JSON files and the two PNG files cannot be copied faithfully that way.
Retyping them risks changing a number. The `.md` files cite these files by key path, so the evidence is not complete until they are copied. Run this once from a PowerShell prompt:

```powershell
$d = 'E:\wt_report\docs\reports\final\report_inputs\E_new_results'
Copy-Item 'E:\wt_app_test\docs\reports\app\app_fps_v1.json' $d
Copy-Item 'E:\wt_eval\docs\reports\app\phone_vs_teacher_v1_report.json' $d
Copy-Item 'E:\wt_eval\docs\reports\app\phone_vs_pc_models.json' $d
Copy-Item 'E:\wt_eval\docs\reports\app\phone_vs_teacher_v1.png' $d
Copy-Item 'E:\wt_eval\docs\reports\app\phone_vs_pc_models.png' $d
```

The two protocol JSON files were written by hand from the source text. Verify them with:

```powershell
fc.exe /b "$d\app_fps_protocol_v1.json" 'E:\wt_app_test\docs\reports\app\app_fps_protocol_v1.json'
fc.exe /b "$d\phone_vs_teacher_v1.json" 'E:\wt_eval\docs\reports\app\phone_vs_teacher_v1.json'
```

If a difference shows (for example line endings), replace the file with `Copy-Item`.
`E:\wt_eval\docs\reports\app\app_fps_protocol_v1.json` also exists. It was not compared with the `wt_app_test` copy. The `wt_app_test` copy is the one named in the spec.
`MANIFEST.json` in the parent folder was not changed. Add these files to it if the manifest should list them.

## Open items to settle before the text goes into the report

1. **Detector hash.** The TFLite file on disk has a different sha256 from the hash recorded in the F13 runs (`phone_vs_pc_models.json -> rows[object_e5_db_phone].file.sha256_matches_expected` is false). Details in `phone_vs_teacher.md`.
2. **F14 has two definitions.** The protocol (amendment 1g) says detector 448x800. `app_fps_v1.json -> conclusion.not_run` says thermal policy app_v10. Use the JSON wording.
3. **Commit `1bf02b9`.** It comes from the task spec. The JSON only says "see git log". Check it.
4. **`lane_layer_a.json` is missing.** The lane student-vs-teacher score on CULane VAL, the lane capacity and the lane domain terms are not measured.
5. **Range V2-M on A73 not measured.** No matched box had a valid V2-M range in the phone column in all 12 runs.
6. **Per-sequence KITTI AbsRel failed** (`ModuleNotFoundError: No module named 'pandas'`), so the range fidelity validity test (Spearman) was not computed.
7. **Evidence for the A73 adaptation numbers** comes from `E5_report.md` and `FA26AI71_Object_Report.md`, which this task did not read.
8. **F12S result** is confounded with thermal state (2 of 3 runs spent about 63 % of samples in MODERATE).
9. **Single clip, single phone.** Every phone number comes from one 20-minute clip on one A73.
10. **Fold count.** The object report says 33 session groups. The trained models use 23 (`a73_adapt.md`).

## Numbers that replace older values

The protocol quotes earlier group-A means from `app_test_protocol_v1`: 5.16 FPS (lane off), 3.51 (CLRNet RFS), 4.33 (student) (`app_fps_protocol_v1.json -> follows`).
The new baseline F0 (CLRNet RFS, replay, 3 runs) gives 5.24 FPS in minutes 0-5 and a warn rate of 3.19 in minutes 5-20 (`app_fps_v1.json -> variants.F0`). The metric definitions and run lengths of the two campaigns may differ. Check before putting old and new figures in one table.
The protocol quotes the old means without stating their metric.
Check `docs/reports/final/stale_numbers.md` for any phone speed figure that should now be replaced.
