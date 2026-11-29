# A_logs: where the training logs and configs of A1 to A4 are (README_CHO_QUAN section A)

Rule followed: no retraining, no new experiments, no test sets opened. Files are located and hashed in place; nothing is copied. SHA-256 values are of the original files on disk, taken 2026-11-26 (`MANIFEST.json` has size and mtime). An earlier pass (commit de580199 on branch `tooling/feat-report-inputs`, worktree `E:/wt_report/docs/reports/final/report_inputs/A_logs/`) holds text copies of some of these files. Those copies were not written byte for byte, so their hashes differ from the originals; use the paths below.

Summary:

| # | Model | Status |
|---|---|---|
| A1 | D-a, D-b, D-c, D-d (E5 detectors) | FOUND: `results.csv` and `args.yaml` of all four runs |
| A2 | UFLDv2 student 800x320 | FOUND: per-iteration train log (834 `ep ...` lines), args, teacher meta, weight-choice file, per-epoch VAL F1 of every saved epoch, export report. The training loop has no validation loss (see B2), so there is no per-epoch validation loss to find |
| A3 | UFLDv2 student 640x256, seeds 17, 29, 43 | PARTLY FOUND: the three `w640_seed*_summary.json`, the args of all three seeds, VAL F1 of every saved epoch (18 files). NOT FOUND: any per-iteration train log (stdout was not redirected) |
| A4 | CLRNet-R18 epochs 10 to 14 | NOT FOUND (the loss lines were never written) |

The README says the A3 summaries are not on branch `lane/exp-week-student640`. That is true for git (`git -C E:/wt_app_test ls-tree -r --name-only lane/exp-week-student640` lists no `w640*` file), but the files exist on disk in `D:/FA26AI71_lane_student/results/`.

## A1. E5 detectors D-a, D-b, D-c, D-d

Folder: `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/` (machine m1_quan, RTX 5060 Ti, runs of 2026-11-02 and 2026-11-03). Each run is Ultralytics; `results.csv` has a header and 30 epoch rows.

| What | Path | SHA-256 |
|---|---|---|
| D-a train/args.yaml | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-a/train/args.yaml` | `8b29e44c02c5783444b9ac83e05cb6f06daf83d2208db0fc162dd98555439faa` |
| D-a train/results.csv | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-a/train/results.csv` | `f9617418690838b93690b296a53de28b0bf42286d93f86c66c7be1b228b9d039` |
| D-a train_meta.json | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-a/train_meta.json` | `0e26186b2e3fdd17738a7a70ffed757267d2c3e3e130414a541f89239ad8c657` |
| D-a result.json | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-a/result.json` | `24a0ef67981660ba593281a76b9dce37a0aaf5f2eb17347a6ead5654a5b73186` |
| D-b train/args.yaml | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-b/train/args.yaml` | `7caff6b928f9e9915ceb59362f109dabf9c018cadab91ea5ae68e813726bc69a` |
| D-b train/results.csv | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-b/train/results.csv` | `4bf76b6cf2f517e624cff64b47a78b4ba282083b35dcab58b230069c01131e9f` |
| D-b train_meta.json | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-b/train_meta.json` | `1ab57190aa365dcd0240034cc3092de5846700e4c31ce524bde245dbfbaa026d` |
| D-b result.json | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-b/result.json` | `a0cc8bad0018ecfb961eb0665d09f04e89fdedc81d89e0e05ddfb5632e913482` |
| D-c train/args.yaml | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-c/train/args.yaml` | `1be6bed28dcb1b3785553ba000c05a1f5d120ae2c71502cbd945ee17d3932464` |
| D-c train/results.csv | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-c/train/results.csv` | `4f43a650a10469989acd1818e889befa4d44909f54bc5de19c81a73d38b91e5a` |
| D-c train_meta.json | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-c/train_meta.json` | `901e287198f77c8377eae25313259fc3571afdc517af18819ac6e654e7917a03` |
| D-c result.json | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-c/result.json` | `9d04f8e12af14b1fb568cf991b90b103137544c37bc0a450e6c757e0d20ddf40` |
| D-d train/args.yaml | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-d/train/args.yaml` | `15752df52582289e831a89c60834695826f18686439fb97c8b26353785c2002c` |
| D-d train/results.csv | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-d/train/results.csv` | `f9bfd9767c26bd4ddcab98cb18114466cb97a353613e764502071178829d8f3b` |
| D-d train_meta.json | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-d/train_meta.json` | `c0383100310e5ebe2b7bfa20f80dd022848da84e742db410e5226b88a45f5624` |
| D-d result.json | `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-d/result.json` | `67af46d60818026d7ab99289faad754dd521b2b3092ca358c38bf38bc5d138a3` |

Other files of the same folder used by the answers: `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/plan_locked.json` (`16774b577ce3d4b58ac71b7d9c9a9679332c34fe9fbeed51e833420938441a50`); `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/winner.json` (`c138b52a69d6c49eda0b64667e251ec235a84eae145492995885c660fa9829bb`); `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-d/overlap_check.json` (`c85faffb5cb40580ebc7b5a9ec9a086260557ff09e02edc77d75a07833038ee8`).

Not hashed on purpose: `D-*_train.log` (Ultralytics progress bars, about 24 MB each), weights, ONNX and TFLite files.

Notes for the report writer:
- D-a is YOLO26n, so its loss columns are `box, cls, l1` (no `dfl`); D-b, D-c, D-d have `box, cls, dfl`.
- `D-d/train/args.yaml` points to the data.yaml of the mixed set (BDD RFS + A73 fold A x10).
- `metrics/mAP50(B)` in `results.csv` is the Ultralytics validation during training (imgsz 960). `result.json` holds the separate 7-class evaluation of the final `.pt` and TFLite files, so the two differ.

Places searched for A1: `git -C E:/wt_app_test branch -a` and `git worktree list` (all local branches; the only copy is the K15 text copy on `tooling/feat-report-inputs`, read with `git -C E:/wt_report ls-tree -r --name-only HEAD`), `D:/FA26AI71_d4/` (found), `G:/My Drive/ADAS` (no E5 run folder at its top level or under `results/`), `E:/` top level (no run folders).

## A2. UFLDv2 student 800x320 (`ufldv2s800`, the lane model of F13)

Folder: `D:/FA26AI71_lane_student/`. The deployed model is seed 43, epoch 20 (`ufldv2s800_student_export_report.json`, key `selection.deployed`).

| What | Path | SHA-256 |
|---|---|---|
| Per-iteration train log of the deployed run (one line per 100 iterations: `ep E it I/83310 loss L loc A ex B kd C s/it`; 834 such lines) | `D:/FA26AI71_lane_student/stage2_l0.25_seed43.train.log` | `fb8a6bb8637f2ad53db5aaaf6b0788378a9cfd5ae1582445fdfa714466f4352d` |
| Same, seed 17 | `D:/FA26AI71_lane_student/stage2_l0.25_seed17.train.log` | `f48e78c46056146f53b8366652ef89d4e6204ab33ba1a07f7f88d653a4431385` |
| Same, seed 29 | `D:/FA26AI71_lane_student/stage2_l0.25_seed29.train.log` | `31e21f16840d7ffaee2d3de85fca8a749c9a081b88bced43f7f18fdc59be37a4` |
| Training config (epochs 30, batch 32, lr 0.001, distill 0.25, hidden 512, grid 100) | `D:/FA26AI71_lane_student/stage2_l0.25_seed43/args.json` | `736fd030efa228e4442240931880f2aabdd761d0aeca8988dea20564269bfd36` |
| Teacher run meta (CLRNet-R18 ONNX sha, 88,880 train images) | `D:/FA26AI71_lane_student/teacher_train/meta.json` | `551192199ae479ad3c9e1e663dde3a4911dca6ac85cb566443c5371bba6c5fb9` |
| Choice of the distillation weight (seed 17: 0.25, 0.5, 1.0) | `D:/FA26AI71_lane_student/results/stage2_weight_choice.json` | `c12d0b1887a7b4eab97c2fee7ead0a75c03c6c33191d083d042616c6e9d793a7` |
| VAL F1, saved epoch 5 | `D:/FA26AI71_lane_student/results/stage2_l0.25_seed43_ep05.json` | `10dc173bbb39ecc73bd84d1c2f462a3366f02510b2e01e3eeacc6c5348263a7c` |
| VAL F1, epoch 10 | `D:/FA26AI71_lane_student/results/stage2_l0.25_seed43_ep10.json` | `3d80832b292bd6d69f7d19748ac99c84dffd4bb9f92a611354e1608a64578f5c` |
| VAL F1, epoch 15 | `D:/FA26AI71_lane_student/results/stage2_l0.25_seed43_ep15.json` | `6700315682a7a802443202ff290584b07dcf75478f2ce76f8eeedcd6ce5e7ba0` |
| VAL F1, epoch 20 (deployed) | `D:/FA26AI71_lane_student/results/stage2_l0.25_seed43_ep20.json` | `6ba1453b7c061ec6b6713eff0b04b575f86158226d8cd569938c27922e9906ab` |
| VAL F1, epoch 25 | `D:/FA26AI71_lane_student/results/stage2_l0.25_seed43_ep25.json` | `27f590a7cad5806c5bb58cfdc8a2b4abb801fae72821e777df3651755b80ab52` |
| VAL F1, epoch 30 | `D:/FA26AI71_lane_student/results/stage2_l0.25_seed43_ep30.json` | `0ad8a452f5b32d127b02e69a0a345e5d866cc61d5911c8adf13a19dabd60c0b2` |
| Export report: per-seed selection, checkpoint sha | `G:/My Drive/ADAS/lane_student_gpu_20261110/ufldv2s800_student_export_report.json` | `9f64e338d1c7b250824dd25e910f2f25affff2cd94f0b5639d60ba3edda4771f` |
| VAL F1 of the fp16 TFLite on the app path | `G:/My Drive/ADAS/lane_student_gpu_20261110/ufldv2s800_student_app_val_fp16.json` | `3a541e3ad59387b46c26d54133e91ce9049aa468bc710c429536093cfca0a721` |
| The TFLite file shipped to the app | `G:/My Drive/ADAS/lane_student_gpu_20261110/ufldv2s800_student_float16.tflite` | `3cfe458aa2770e537d9043c2617fb402e82254397a7a40008fad829e3666d2b4` |

How the epoch and seed were picked is in `B_answers.md` B2, with source lines. Training script: `E:/wt_lane_student/scripts/lane/train_ufldv2_student.py`; student network: `E:/wt_app_test/scripts/lane/ufldv2_student.py`.
The stage 1 logs (no distillation) `stage1_seed{17,29,43}.train.log` and the weight-search logs `stage2_l0.5_seed17.train.log`, `stage2_l1.0_seed17.train.log` are in the same folder. `stage2_l1.0_seed17_aborted_diskfull_20261108.train.log` is an aborted first attempt (disk full). They are not hashed because the report does not cite them.

Places searched for A2: `D:/FA26AI71_lane_student/` (found), `G:/My Drive/ADAS/lane_student_gpu_20261110/` (the `.tflite`, the two JSON files above and a `.sha256.json` only), `git -C E:/wt_app_test ls-tree -r --name-only lane/exp-ufld-student-gpu` (code only), `E:/wt_lane_student/scripts/lane/` (training script).

## A3. UFLDv2 student 640x256, seeds 17, 29, 43

| What | Path | SHA-256 |
|---|---|---|
| Summary, seed 17 | `D:/FA26AI71_lane_student/results/w640_seed17_summary.json` | `4a6c2b2073bd6aa6ea16f909b68c1283a55a325a167263ebcd2459d9bedd3b0b` |
| Args, seed 17 | `D:/FA26AI71_lane_student/w640_seed17/args.json` | `33f4afc55fe8d2cfa7b75c8aa772ceb4aba85efe91250c9b569579b4938704c0` |
| VAL F1 of saved epoch 30, seed 17 (epochs 5, 10, 15, 20, 25 sit next to it, same name pattern; all 18 are hashed in `MANIFEST.json`) | `D:/FA26AI71_lane_student/results/w640_seed17_ep30.json` | `c0a7f238cf8212300663fcf45f1e2cd31417d2649370481f002eb05d9b9cdcaf` |
| Summary, seed 29 | `D:/FA26AI71_lane_student/results/w640_seed29_summary.json` | `08d0c9817f5aa77bbcbc2f0d309b23d3631fa7bf441fe21fa848491a114c02b5` |
| Args, seed 29 | `D:/FA26AI71_lane_student/w640_seed29/args.json` | `277c479a68d164270915d251092c833811f354d5b3993fd83b62e4fef7e2cfbe` |
| VAL F1 of saved epoch 30, seed 29 (epochs 5, 10, 15, 20, 25 sit next to it, same name pattern; all 18 are hashed in `MANIFEST.json`) | `D:/FA26AI71_lane_student/results/w640_seed29_ep30.json` | `9c8a80ac98a3bf3e076ea91adf07906b85a5a49aa64ccb0ac59ed9dd5d73b0e5` |
| Summary, seed 43 | `D:/FA26AI71_lane_student/results/w640_seed43_summary.json` | `5f310e6aefd22053d6ac58370af36b33318adf42aec8bb8a604aee61b2d13fbd` |
| Args, seed 43 | `D:/FA26AI71_lane_student/w640_seed43/args.json` | `21f3e4bc3ac1df48defe2850bda14a7aa6ab32859d0e640bab4821de2352c7f3` |
| VAL F1 of saved epoch 30, seed 43 (epochs 5, 10, 15, 20, 25 sit next to it, same name pattern; all 18 are hashed in `MANIFEST.json`) | `D:/FA26AI71_lane_student/results/w640_seed43_ep30.json` | `d1698deff3a336e88c13b8b5fad0ae79b4b43582c673dab7eca68ee7bcbe4cd0` |

Training log: **NOT FOUND**. `E:/wt_week_lane/scripts/lane/week_l1_student640.sh:19-21` starts `train_ufldv2_student.py --out $R --seed $S --epochs 30 --distill 0.25` without redirecting stdout, so the `ep E it ...` lines went to the terminal. Places searched: `D:/FA26AI71_lane_student/*.log` and `*.sh` (grep `w640`: no hit; `queue_stdout.log`, `student_queue.log`, `student_stage2.log`, `stage2_nohup.log`, `student_rt1.log` have no line starting `ep `), `D:/FA26AI71_lane_student/w640_seed*/` (only `args.json` and `.pth` files), `E:/week_runs/`, `D:/FA26AI71_lane_phone/`, `D:/JOBS`, `E:/wt_week_lane`, `git -C E:/wt_app_test log --all --diff-filter=A --name-only -- "*w640*" "*student640*"` (only the K15 copies of the results, no log), the tree of branch `lane/exp-week-student640`.

## A4. CLRNet-R18, loss of epochs 10 to 14

**NOT FOUND. The loss lines were never written.** The reported runs are `clrnet_confirm_seed17`, `clrnet_confirm_seed29`, `clrnet_confirm_seed43` (15 epochs, checkpoint `14.pth`). Their `train.log` files hold loss lines for epochs 0 to 9 only (569, 587 and 569 lines containing `epoch:`; the last epoch printed is 9 in the seed 43 and 29 files, checked now; seed 17 checked by the earlier pass). The expression `epoch: *1[0-4]` matches nothing in the three `train.log` files or in the `20260924_*/log.txt` files below them. The resume attempts of 2026-09-25 wrote run folders with the config header only. The Lane Task 2 report states the same (`docs/reports/task2/Task2_Lane/Bao_cao_Lane_Task2_FA26AI71.md:418`, read by the earlier pass on branch `tooling/feat-report-inputs`, not re-read here).

What exists instead:

| What | Path | SHA-256 |
|---|---|---|
| Seed 17 train log (epochs 0 to 9) | `E:/FA26AI71_Quan/artifacts/experiments/clrnet_confirm_seed17/output/train.log` | `d639290d9b79c19880d0380597dd700e72e23364b213538672444ad0c4fc6692` |
| Loss of epochs 0 to 9 of the three seeds (plot data) | `E:/wt_report/docs/reports/task2/Task2_Lane/analysis/lane_loss_curves.json` | `7c844185ca91de83536ecd61d21b3a28832efcfc8ee5c1a7da329a31838b51a8` |

Places searched for A4: `E:/FA26AI71_Quan/artifacts/experiments/clrnet_*` (`train.log`, `*/log.txt`), `D:/FA26AI71_lane_curve/artifacts/experiments/` (earlier pass: `clrnet_rfs_seed*` and `clrnet_laneiou_seed*` logs, same epoch 0 to 9 limit), `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/L-a/train.log` (a different 640x256 model), `find D:/ E:/FA26AI71_Quan E:/wt_report -maxdepth 6 -name work_dirs` (none), `G:/My Drive/ADAS` (`grep -rl clrnet_confirm --include=*.log`: no hit), `git -C E:/wt_app_test ls-tree lane/exp-task2-repro` (only `lane_loss_curves.json` and the `run.log` of the post-hoc scoring), `git log --all -S"epoch: 12" -- "*.log"` (no hit).

## Drive listing for the record

`G:/My Drive/ADAS/` top level on 2026-11-26 includes `lane_student_gpu_20261110`, `results`, `evidence_pack_v1`, `lane_rv2_v3`, `app_fps_handoff_20261112` and `prototype_20261110`. The per-run training folders of A1, A3 and A4 are not on the Drive.
