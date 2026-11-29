# Kiro spec — amendment 56a: fine-tune the lane student with owner ego-lane labels, evaluate the registered gates

Read `docs/reports/app/app_fps_protocol_v1.json` -> `amendment_56` (`addendum_56a_lane_labels`, `step0_result`, `step1_result`) and
`amendment_13` (offline gates G3 / CULane F1) first. Do not commit. **D: has ~2.8 GB free: write NOTHING new on D: (stop rule
2.5 GB); all outputs under `E:/week_runs/a56/`.** Run training / eval in WSL (`/home/admin_mugen/adas_exp/.venv`, torch cu128) as
`scripts/lane/finetune_student_a73.py` docstring says.

## Inputs
- Owner labels: `E:/week_runs/label_lane/labels_lane.csv` (`frame_id,status,edited,ego_left_1920,ego_right_1920`; status ok / skip /
  empty; lines = JSON lists of [x, y] in 1920x1080 full-frame px, empty = no line) + `E:/week_runs/label_lane/frames.csv`
  (`frame_id,segment,video_ms,split,kind,...`). Use only status == ok. split train (253 ok) / val (64 ok).
- Video: `E:/A73_raw/drive_20261004/raw/Movies/LaneTeach/LaneTeach_<segment>.mp4` (frame at video_ms).
- Existing recipe run: `D:/FA26AI71_lane_student/a13_d2_seed17/args.json` (a73 pseudo v2 dir, CULane dir, teacher dir) — read only.

## 1. `scripts/lane/owner_lane_labels.py`
Convert owner frames to the `a73_pseudo_labels.py` v2 labels.jsonl format in `E:/week_runs/a56/owner_labels/` (img = the app lane
input crop exactly as a73_pseudo_labels.py, slots in CULane 1640x590 crop coordinates). Owner ego-left -> slot 1, ego-right ->
slot 2 (map full-frame px to the crop the same way the pseudo-label script maps the other direction; clip to the crop rows).
Outer slots 0 / 3: CLRNet pseudo-label of that frame if the existing pseudo v2 set has it, else run CLRNet on the frame with the
pseudo-label script functions; if none, mark the slot ignored. Owner "no line" (empty) -> slot absent (exist 0, NOT ignored).
Rows carry `"val": split == "val"`, `"owner": true`. Test: round trip of a synthetic line (full frame -> crop -> full frame
within 1 px).

## 2. `scripts/lane/owner_ego_eval.py`
For a model (torch checkpoint OR fp32 onnx) run on the owner val frames (and separately train frames, report only): decode
4 slots -> full-frame lanes (same mapping as the app / lane_replay) -> ego pair with `scripts/phone/lead_ext_replay.py ego_lane`
on 1920x1080. Per frame per side: match if both owner and model lines exist and the CULane 30 px mask IoU >= 0.5
(reuse `scripts/lane/a73_eval.py` IoU function, drawn at 1920x1080 with width 30 * 1920/1640), or both absent. Frame match =
both sides match. Report: frame match %, ego-left match %, ego-right match %, on all / hard / edited subsets, + list of
mismatched frame ids. Baseline = `D:/FA26AI71_lane_student/a13_d2_export/ufldv2s800_student_a13d2.onnx` (fp32), read only.
Test: a model output equal to the owner lines -> 100 %.

## 3. Training (finetune_student_a73.py — add only what is needed, keep defaults byte-identical)
Add `--owner DIR` (owner labels.jsonl) and `--owner-repeat N` (owner train rows repeated N times per epoch, default 0 = off).
Recipe (amendment 56a): `--a73 <pseudo v2 dir from args.json> --culane <dir> --teacher-dir <dir> --init
D:/FA26AI71_lane_student/a13_d2_seed17/ep08.pth --owner E:/week_runs/a56/owner_labels --owner-repeat 4 --culane-ratio 2 --epochs 8
--batch 32 --lr 1e-4 --distill 0.25`, seeds 17 / 29 / 43, `--out E:/week_runs/a56/ft_s<seed>`. Owner val rows never trained.
Pseudo-label rows of frames that are owner frames: owner row wins (drop the pseudo duplicate). Save only the final epoch.
Check `ep08.pth` loads as init for the a13d2 architecture (it is the a13 d2 run's final epoch).

## 4. Gates (amendment 56a) — compute and report, do not tune
For baseline a13d2 and each seed: owner-val frame match % (all / hard / edited), ego-left on hard; G3 and CULane VAL F1 exactly
as amendment 13 computed them (find the scripts / commands used there — `score_g3_frame.py`, `a73_eval.py`, CULane val eval —
and run the same for each seed; export fp32 onnx per seed to `E:/week_runs/a56/ft_s<seed>/model.onnx` if the eval needs onnx).
Gate: mean over seeds owner-val frame match >= baseline + 10 points AND hard-subset ego-left match up AND G3 >= 0.8727 AND
CULane F1 >= 0.7586 (each seed reported). Write `E:/week_runs/a56/ft_gates.json`.

Reply with diff summary, pytest counts (`python -m pytest tests -q -k "lane or carla or phone"` or the relevant files), per-seed
table, gate verdict, wall times.
