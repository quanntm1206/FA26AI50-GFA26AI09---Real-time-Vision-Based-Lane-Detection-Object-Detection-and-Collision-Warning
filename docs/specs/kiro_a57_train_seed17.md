# Kiro spec — amendment 57 steps 4-5: train seed 17 with the extra sources + early-stop gates

Read `docs/reports/app/app_fps_protocol_v1.json` -> `amendment_57` (incl. `label_qc_fix_before_numbers`) and `amendment_56`
(`result_56a`: how you ran owner eval / G3 / CULane F1 last time) first. Do not commit. D: read only; outputs under
`E:/week_runs/a57/`. Another job may still use `E:/week_runs/a56b/` (read only).

## 1. `finetune_student_a73.py`: `--extra PATH:RATIO` (repeatable)
Each PATH = a labels.jsonl (v2 rows, `ignore` honoured, `val`/`split == heldout` rows never trained) with images relative to its
folder; per epoch draw `round(RATIO * n_a73_pseudo_train)` rows from it (with replacement if needed, seeded). Flags off ->
behaviour and args.json byte-identical to now (test). Owner rows as in 56a (`--owner --owner-repeat 4`).
Sources:
- `E:/week_runs/a57/carla_labels/labels.jsonl:0.5` (train split only)
- `E:/week_runs/a57/bdd_labels/labels_egoleft.jsonl:0.5`
Recipe otherwise = the 56a command (init `D:/FA26AI71_lane_student/a13_d2_seed17/ep08.pth`, pseudo v2, CULane, teacher dir,
`--culane-ratio 2 --epochs 8 --batch 32 --lr 1e-4 --distill 0.25`), seed 17, `--out E:/week_runs/a57/ft_s17`, export fp32
`model.onnx` as in 56a.

## 2. Early-stop gates (seed 17 only; compute and report, do not tune)
- (a) CARLA held-out maps: run `scripts/carla/carla_lanes_clrnet.py --model student --student-onnx <onnx>` on the Town02 +
  Town10HD episodes of `E:/carla_onc/capture_onc_v2` (episode list from `E:/week_runs/a54/episodes.txt` filtered by map), for
  BOTH the baseline a13d2 fp32 onnx (read only, D:) and ft_s17; then `geo_hold_lanes_replay.py` (as amendment 56 step 1, cam_in
  of `E:/week_runs/a53v2b`), `warn_rules_replay.py --variants base` (WSL, as `E:/week_runs/a56_score.sh`), `score_onc.py`
  (gt cache `E:/week_runs/a53v2b/gt_cache`), and the false-onset classifier `E:/week_runs/a54_g1.py <replay dir>` restricted to
  those episodes. Report per model: oncoming+adjacent false onsets, all false, CCFhos+CCFtap missed. Gate (a): ft_s17 onc+adj
  false <= 0.5 x baseline AND CCF missed <= baseline.
- (b) `scripts/lane/owner_ego_eval.py` on owner val (64): ego-left match >= baseline (85.94 %) AND frame match >= 81.25 - 1.5625.
- (c) G3 (same chain as 56a) >= 0.8727 AND CULane VAL F1 >= 0.7586.
Write `E:/week_runs/a57/early_stop.json` with all numbers and the verdict (PASS only if a, b and c all pass).

Tests for `--extra`. Reply with diff summary, pytest counts, training wall time, the gate table and verdict.
