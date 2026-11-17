# CLRNet-R18: loss of epochs 10 to 14

Result: **NOT FOUND** for the reported runs (`clrnet_confirm_seed17`, `clrnet_confirm_seed29`, `clrnet_confirm_seed43`; 15 epochs, checkpoint `14.pth` scored). The loss lines of epochs 10-14 were never written, so there is nothing to recover. The Lane Task 2 report already says so: `docs/reports/task2/Task2_Lane/Bao_cao_Lane_Task2_FA26AI71.md:418` ("CLRNet chỉ có loss epoch 0-9: các epoch 10-14 chạy qua các lần resume không ghi dòng loss").

## What the logs of the seed 17 confirm run contain

`E:/FA26AI71_Quan/artifacts/experiments/clrnet_confirm_seed17/output/`

- `train.log` and `20260924_154047_lr_6e-04_b_16/log.txt`: 569 loss lines each, epoch 0 to 9 (last checked line `train.log:838`, `epoch: 9  step: 50196`). A search for `epoch: 10` to `epoch: 14` finds no match in this folder.
- Five more run folders `20260925_0711*/log.txt` from the resume attempts of 2026-09-25 07:11. They contain only the config header and loader messages (e.g. `20260925_071141_lr_6e-04_b_16/log.txt:317-318`), no loss line.
- The resume requests are `resume_request_20260925T0710*.json` and `...T0711*.json` in the parent folder.

A count of lines matching `epoch: 1[0-4]` over every `log.txt` and `train.log` under `E:/FA26AI71_Quan/artifacts/experiments/` matched only `clrnet_screen_seed17`. That is a different, earlier run (screening run, started 2026-09-18, different step count per epoch: epoch 10 starts at step 42594). It is not the reported model, so it was not copied.

## Places searched

- `E:/FA26AI71_Quan/artifacts/experiments/clrnet_*` (`log.txt`, `train.log`, `resume_request_*.json`, `run_request.json`)
- `D:/FA26AI71_lane_curve/artifacts/experiments/` (`clrnet_rfs_seed{17,29,43}.train.log`, `clrnet_laneiou_seed{17,29,43}.train.log`, `epochs = 15` in the config header): same picture, loss lines for epoch 0-9 only, no match for `epoch: 1[0-4]` in any of the seven files. These are curve-experiment runs, not the reported confirm runs.
- `D:/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/L-a/train.log` (CLRNet-R18 at 640x256, 15 epochs; a different model, not the 800x320 reference): no match for `epoch: 1[0-4]`.
- `D:/` and `E:/wt_report/docs/reports/task2/Task2_Lane/analysis/` (`lane_loss_curves.json` has epoch 0-9 only; no `work_dirs` folder anywhere on `D:`)

If the original machine kept a `work_dirs/.../log.txt` per resume, that would be the only other place; none was found on these disks.

## What exists instead

Epoch 0-9 loss of the three seeds: `docs/reports/task2/Task2_Lane/analysis/lane_loss_curves.json` (plot `lane_loss_curves.png`). The final checkpoint is identified by its SHA-256 in `docs/reports/task2/Task2_Lane/provenance/lane_run_provenance.md` (seed 17: `db2824a8c380`, VAL F1 80.38, test F1 79.29).
