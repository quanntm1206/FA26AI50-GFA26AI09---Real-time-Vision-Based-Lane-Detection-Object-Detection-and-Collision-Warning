# UFLDv2 student 640x256 (`ufldv2s640`), seeds 17, 29, 43

Same student, recipe and teacher as the 800x320 model (see `../ufldv2s800_student/README.md`), with the network input changed to 640x256 and distillation weight fixed at 0.25. This is the only variable that changed (protocol amendment text in `E:/wt_week_lane/docs/reports/lane/phone_lane_ufld_student_protocol_v1.json:38`).

## Files

| File | Content | Original |
|---|---|---|
| `w640_seed17_summary.json`, `w640_seed29_summary.json`, `w640_seed43_summary.json` | Best epoch, VAL full / curve F1, gate result, QDQ ONNX sha256 and VAL F1 of the QDQ ONNX with lane cleaner v3 | `D:/FA26AI71_lane_student/results/` |
| `results/w640_seed{17,29,43}_ep{05,10,15,20,25,30}.json` | VAL F1 (full and curve subset) of every saved epoch | same folder |
| `args_w640_seed17.json` | Arguments of the seed 17 run (`epochs 30`, `batch 32`, `lr 0.001`, `distill 0.25`, `hidden 512`, `grid 100`) | `D:/FA26AI71_lane_student/w640_seed17/args.json` |

The args files of seeds 29 and 43 are in `D:/FA26AI71_lane_student/w640_seed{29,43}/args.json`; they were not opened for this copy.

## Result (VAL full F1, gate >= 0.755368)

| Seed | Best epoch | VAL full F1 | Gate |
|---|---|---|---|
| 17 | ep10 | 0.759671 | pass |
| 29 | ep20 | 0.758502 | pass |
| 43 | ep25 | 0.748902 | fail |

Mean of the three, computed from the three summary files: 0.755692. That is 0.000324 above the gate, which is much smaller than the spread between seeds. Selection rule: the saved epoch with the best VAL full F1 per run, see `E:/wt_week_lane/scripts/lane/week_gate_student640.py:3`. Test set not used (`"test_used": false`).

## Training log: NOT FOUND

No per-iteration training log of the 640x256 runs exists under a file name of its own.

- `E:/wt_week_lane/scripts/lane/week_l1_student640.sh:19-21` runs `train_ufldv2_student.py --out $R --seed $S --epochs 30 --distill 0.25` without redirecting stdout, so the `ep E it I/T loss ...` lines went to the terminal that ran the script.
- Places searched: `D:/FA26AI71_lane_student/` (no `w640*.log`; `queue_stdout.log` only mentions the stage 1 runs; `student_queue.log`, `student_stage2.log`, `stage2_nohup.log` have no `ep E it` lines), `E:/wt_week_lane/scripts/lane/`, `D:/FA26AI71_lane_phone/`.
- The per-epoch evidence that remains is the VAL F1 of every saved epoch (the `results/` files). `to_csv.py` turns them into `epoch,val_f1` rows only if a training log is given; without a log use the JSON files directly.
