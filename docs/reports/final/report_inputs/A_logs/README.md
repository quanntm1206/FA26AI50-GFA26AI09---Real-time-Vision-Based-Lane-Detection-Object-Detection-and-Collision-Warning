# A_logs: status of the requested training logs (A1 to A4)

| Brief | Model | Status | Folder |
|---|---|---|---|
| A1 | E5 detectors D-a (yolo26n), D-b (yolo11n s17), D-c (yolo11n s29), D-d (yolo11n s17 + A73 fold A x10) | Done: `results.csv`, `args.yaml`, `train_meta.json`, `result.json` of every run | `D-a/`, `D-b/`, `D-c/`, `D-d/` |
| A2 | UFLDv2 student 800x320 | Partly done: args, teacher meta, weight choice, VAL F1 of all saved epochs of the deployed run (seed 43), export report, README with the checkpoint choice. **The per-iteration train log is not copied** (see the README there) | `ufldv2s800_student/` |
| A3 | UFLDv2 student 640x256, seeds 17, 29, 43 | Done for the three summaries and the VAL F1 of all 18 saved epochs. **No per-iteration training log exists under its own name: NOT FOUND**, places listed in the README there | `ufldv2s640_student/` |
| A4 | CLRNet-R18 epochs 10 to 14 | **NOT FOUND**: the loss lines were never written; places searched in the README there | `clrnet_r18/` |
| tool | `to_csv.py` converts a copied log to `epoch,train_loss,val_loss,val_f1,val_map50` | Done | this folder |

## Where the files of A1 come from

All from `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-*/` (machine m1_quan, RTX 5060 Ti, runs of 2026-11-02 and 2026-11-03):

- `results.csv`, `args.yaml` from `D-*/train/`.
- `train_meta.json`, `result.json` from `D-*/`.
- Content is the same text as on disk. Numbers are not recomputed. The 30 rows of each `results.csv` give the per-epoch train and validation losses and the BDD val mAP50 of the Ultralytics validation during training (imgsz 960). The mAP50 in `result.json` (`pt`, `tflite`) is the separate 7-class evaluation of the final files, so it differs from the last row of `results.csv`.
- D-a is the YOLO26n run, so its loss columns are `box`, `cls`, `l1` (no `dfl`); D-b, D-c, D-d have `box`, `cls`, `dfl`.
- `D-d/args.yaml` points to the `data.yaml` of the mixed set (BDD RFS + A73 fold A x10, `train_list.txt` not copied: 7.8 MB list of image paths). `result.json` of D-d: `data: bdd+a73_foldA_x10`.
- Not copied on purpose: `*_train.log` (24 MB each, Ultralytics progress bars; the brief says they are not needed), weights, ONNX and TFLite files.

Key values for the report (all from the copies): D-b best.pt mAP50 0.580038, TFLite fp16 544x960 0.574809; D-c 0.576169 / 0.574526; D-d 0.582635 / 0.578826; D-a 0.574228 / 0.574236. Gate G1 0.5673 (7 classes) is passed by all four TFLite files (`G1_pass: true`).

## Files that still have to be copied by hand (the shell was not available for this task)

PowerShell, run from the repo root. These copy the logs unchanged; then run `to_csv.py` as shown in the README of each folder.

```powershell
$d = "docs/reports/final/report_inputs/A_logs"
# A2: per-iteration train log of the deployed student run (about 835 lines) and its two sibling seeds
Copy-Item "D:/FA26AI71_lane_student/stage2_l0.25_seed43.train.log" "$d/ufldv2s800_student/"
Copy-Item "D:/FA26AI71_lane_student/stage2_l0.25_seed17.train.log" "$d/ufldv2s800_student/"
Copy-Item "D:/FA26AI71_lane_student/stage2_l0.25_seed29.train.log" "$d/ufldv2s800_student/"
python "$d/to_csv.py" "$d/ufldv2s800_student/stage2_l0.25_seed43.train.log" `
    --student-results "$d/ufldv2s800_student/results" --prefix stage2_l0.25_seed43 -o "$d/ufldv2s800_student/train_curve.csv"
```

The CSV of the Ultralytics runs is `python to_csv.py D-b/results.csv -o D-b/results_flat.csv` (same for D-a, D-c, D-d).

## Byte-level note

The copies were written with the file tool, not with a file copy. The text is the same line for line; the `results.csv` files match the originals in size (3575, 3576, 3567, 3580 bytes). The `args.yaml`, `result.json`, `train_meta.json` and the other JSON copies have no newline at the end of the file, so they are 1 byte shorter than the originals and their SHA-256 differs from the original's. Compare content, not hashes, against `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/`. Files copied with `Copy-Item` (the logs in the section above) are byte-identical.

## Units used by `to_csv.py`

`epoch` is the number of completed epochs (1-based). Losses are dimensionless. `val_f1` is a fraction 0 to 1 (CULane VAL F1 at IoU 0.5). `val_map50` is a fraction 0 to 1. Details at the top of `to_csv.py`.
