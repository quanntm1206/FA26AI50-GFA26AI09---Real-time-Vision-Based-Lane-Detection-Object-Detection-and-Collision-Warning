# A73 adaptation experiment (registered protocol, results pending)

Report targets: VII.3 (limitations / future work). If the results arrive in time: IV.4.6 and VI.1.7.

Source: `E:/wt_eval/docs/reports/object/a73_adapt_v1.json` (schema `a73_adapt_v1`, registered 2026-11-17).
The file is not copied into this folder. Copy it with the command in `README.md`, "Pending copies".

Status of the protocol (`-> status`): registered before any X1 / X2 training run (user plan approved 2026-11-17).
**No result of this experiment exists in the sources used here.**

## Question (`-> question`)

Does adding A73 data (human labels of fold A, then D1 pseudo-labels of other A73 sessions) make the phone detector better on held-out A73, without forgetting BDD?

## Evidence before the experiment (`-> evidence_before`)

D-d is yolo11n, seed 17, trained on BDD with repeat-factor sampling plus 298 human-labelled A73 fold-A frames repeated 10 times.

| Quantity | Value |
|---|---|
| BDD val 7-class mAP50 of D-d | 0.5788 (`.pt`); a second figure 0.5826 follows in the source text without a label |
| Fold B AP7, D-d | 0.4217 |
| Fold B AP7, D-b | 0.3479 |
| Difference | +0.074, CI above 0 |
| Seeds | 1, so the evidence is weak (the protocol says "1 seed = weak") |

The protocol cites `docs/reports/e5/E5_report.md` and `docs/reports/object/FA26AI71_Object_Report.md` for these numbers. This task did not read those two files.
Check the numbers against them before quoting.

## Recipe (`-> recipe`)

`object_rv2/e5/e5.py` RECIPE unchanged: imgsz 960, 30 epochs, SGD lr0 0.002, batch 16, seed per run, COCO `yolo11n.pt` init, 7 classes. Only the data list and the seed change.

## Folds (`-> folds`)

- 23 session groups have frames: 11 in fold A (train) and 12 in fold B (held out). Source: `D-d/overlap_check.json`. A copy is at `../C_folds/overlap_check.json` in this report-inputs tree.
- Fold B is `eval_taskC/frames_test_B.txt`: 299 frames, ground truth "GT4w2 provisional".
- Inconsistency noted in the protocol (`folds.note_C1`): `FA26AI71_Object_Report.md:69` says 33 session groups. The packs contain frames from 23 of them. 23 is the number used by every trained model. Use 23 in the report.
- Leakage (`folds.leakage`): fold A includes session `20261004_130656`, the session of the FPS clip `a73_130656_20min`. A phone run of an A73-trained detector on that clip measures speed only, not accuracy or fidelity.
  This is why the phone gate below is "speed only".

## Experiments (`-> experiments`)

- X1: D-d recipe with seeds 29 and 43 (seed 17 is the existing D-d). Compare the 3-seed D-d with D-b on fold B.
- X2: D-e = D-d data + D1 pseudo-labels (conf >= 0.5, 7 classes, boxes under 8 px high dropped) on frames sampled at 1 Hz, at most 3000 frames, from A73 sessions that are not in fold B and not the fold-A pack frames.
  Seed 17 first. Seeds 29 and 43 only if seed 17 passes.

## Metrics (`-> metrics`)

BDD val 10k 7-class mAP50 (`best.pt`, imgsz 960) and TFLite fp16 544x960 mAP50. Fold B AP7 (AP50 over the 7 classes, the scorer of the D-d vs D-b comparison in the object report).
Paired bootstrap over fold B session groups, 2000 resamples, seed 17.

## Gates (`-> gates`)

| Gate | Rule |
|---|---|
| keep_bdd (G1) | mean over seeds of BDD val 7-class mAP50 >= 0.5673 |
| a73_gain | fold B AP7 (mean over seeds) >= D-b + 0.03, and the paired bootstrap 95% CI of the difference is above 0 |
| X2_vs_X1 | X2 preferred only if fold B AP7 >= X1 + 0.02 with CI above 0, otherwise X1 (simpler data) |
| parity | exported TFLite fp16 544x960 passes parity A/C/D of `app_test_protocol_v1`: abs(dmAP50) <= 0.01, P and R within 0.02, box match >= 0.95 |
| phone | F15 = F13 with the winning detector: T10, L3, det_rate >= 5 on 3 runs (speed only, see leakage) |

Forbidden (`-> forbidden`): BDD test, CULane test, sealed sets; changing RECIPE; adding seeds after seeing results.
Negative results (`-> negative_results`): reported as such.

## Results

Pending. Fill this table when the runs finish. Do not fill it with estimates.

| Run | BDD val mAP50 (pt) | BDD val mAP50 (TFLite fp16 544x960) | Fold B AP7 | Difference vs D-b (95% CI) | G1 | a73_gain | parity |
|---|---|---|---|---|---|---|---|
| D-b (reference) | pending | pending | 0.3479 (from `evidence_before`) | n/a | n/a | n/a | n/a |
| D-d seed 17 | 0.5788 | pending (the source also gives 0.5826 without a label; check which export it is) | 0.4217 (from `evidence_before`) | +0.074, CI above 0 (from `evidence_before`) | pending | pending | pending |
| D-d seed 29 (X1) | pending | pending | pending | pending | pending | pending | pending |
| D-d seed 43 (X1) | pending | pending | pending | pending | pending | pending | pending |
| D-e seed 17 (X2) | pending | pending | pending | pending | pending | pending | pending |
| D-e seed 29 (X2, only if seed 17 passes) | pending | pending | pending | pending | pending | pending | pending |
| D-e seed 43 (X2, only if seed 17 passes) | pending | pending | pending | pending | pending | pending | pending |
| F15 phone run (3 runs, speed only) | n/a | n/a | n/a | n/a | n/a | n/a | pending |

## Text for VII.3 until the results exist

The error analysis names the A73 domain as the largest measured gap for the object and range parts (see `phone_vs_teacher.md`).
We registered an adaptation experiment on 2026-11-17, before any training run: the D-d recipe with three seeds, and a second variant that adds teacher pseudo-labels from further A73 sessions.
The single-seed evidence so far is a gain of 0.074 AP7 on the held-out A73 fold (0.4217 against 0.3479) with BDD mAP50 at 0.5788. The experiment has fixed gates for BDD retention, A73 gain, and phone parity.
Its results are not part of this report. Any result, including a negative one, will be reported as registered.
