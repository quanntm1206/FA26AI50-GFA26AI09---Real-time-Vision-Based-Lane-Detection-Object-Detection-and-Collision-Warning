# W2 / W3 pre-registration (written 2026-10-29, BEFORE any W2 training run or W3 threshold search)

Plan: object-improve-ttc-fp-speed-d5 (object side only; Khang's runtime/fusion untouched, models plugged in via
`--det-result` / `--det-engine`).

## Already known (post-hoc, not part of the tests below)
- D4-7c was NOT accepted (`taskC/d4_7c_decision.json`: fold A CI includes 0). Runtime model = D1 (`d1_rfs_best.pt`,
  sha256 f5d7772f…, packaged as yolov8s variant d1_rfs).
- GT4 (`object_rv2/d5_labels`, 2026-10-29) = GT3c + agent (Claude) verdicts on 2619 never-reviewed candidate clusters.
  On GT4, D4-7c − D1 AP7 = +0.041 (fold A, CI [−0.002, +0.090]) / +0.053 (fold B, CI [+0.029, +0.074]); GT3c reproduced
  exactly (`d5/gt4_table_v1.json`). Agent–human agreement on a 100-tile blind sample is pending (user review).
- D4 misses cars < 25 px about twice as often as D1 (report v2, failure analysis) -> motivates R3.

## W2 candidates (`Phân chia/Integration_Triet_Khang/docker/d4-train/jobs_w2.json`)
All: D4-7c recipe (parent D1 seed 17, epochs 12, lr0 0.002, batch 16, patience 5, SGD, deterministic, h_repeat 10,
s_repeat 2, ignore_mask true, classes [0,1,2,3,4,6,7]), D4 pack index sha bc909ee2…, folds A/B × seeds 17/29/43, this PC
(RTX 5060 Ti 16 GB). Batch drops only on CUDA OOM (recorded in `overrides`).
- **R1** imgsz 1280 (train, val, A73 eval and latency at 1280).
- **R3** + BDD train images with ≥ 8 cars of normalised height < 0.035 repeated once more (`bdd_small_car_repeat` 1,
  ~10 k extra lines, +11 %).
- **R2 (exploratory, not decision-eligible)** YOLOv8s-P2, backbone transferred from D1 (219/437 tensors), epochs 30,
  lr0 0.01, patience 10, seed 17 only. Reported as a single-seed observation.
- Dropped from the plan, recorded here: distillation from D1 (needs a custom trainer) and hard-negative training (risk of
  unlabelled true objects in pool frames). Re-planning them needs a new pre-registration.

## Evaluation (fixed now)
1. **A73 AP7 on GT4** (primary): predictions FP16 at the run's imgsz, conf ≥ 0.25, IoU 0.5, remap on, same scorer and
   GT4 files (`d5/gt4/<fold>`). Candidate boxes not yet judged in GT4 are reviewed (agent sheets, same verdict vocabulary,
   then included in the blind human sample size rule below) before the decision; unreviewed boxes are excluded and counted.
   Paired session-cluster bootstrap, 2000 draws, seed 17, mean of 3 seeds per side (`seven_class_lib`).
   Sensitivity: GT4s (sure-only verdicts) and GT3c.
2. **BDD7** guard: BDD val mAP50-95 over the 7 classes of every run ≥ 0.3747 (D1 s17 − 0.005, as for D4-7c).
3. **KITTI Tracking no-harm** (`object_rv2/ttc_metrics/box_for_ttc.py`, all 21 sequences, imgsz = run's imgsz, seed-17
   run of each fold, 2000 sequence-bootstrap draws): candidate − D1 upper CI of E2 TTC MAE ≤ +10 % of D1's value, and
   lower CI of first-seen median ≥ −5 m.
4. **Latency guard**: detector-only TensorRT FP16 engine (`object_rv2/export/build_trt_engine.py`), batch 1, p95 over 500
   frames after 50 warm-up on the RTX 5060 Ti with the GPU otherwise idle: ≤ 1.5 × D1@960 p95 (same setup).
   Also measured (reported, not decisive) on the RTX 4060 laptop and in `parallel_perception.py --det-engine`.
5. CARLA TTC/FCW (W0 scorers `score_ttc.py`, `ttc_v2.py`, 3 captures): reported, not decisive (runtime-dependent).

## W2 decision rule
- A candidate is **accepted** when AP7(candidate) − AP7(D1) on GT4 has CI95 > 0 in BOTH test folds AND guards 2–4 pass.
- If several are accepted: the one with the highest fold-mean AP7 on GT4. If none: runtime keeps D1.
- Secondary (reported): candidate − D4-7c on GT4 (same folds/seeds); GT4s / GT3c sensitivity; per-class AP; recall of
  cars < 25 px.

## W3 (false alarms, no training)
- Per-class confidence thresholds τ_c for the runtime model (D1, and the W2 winner if any), searched on one fold's
  test frames (GT4) on the grid 0.20…0.60 step 0.05, maximising F1 subject to recall drop ≤ 1 point vs τ = 0.25, then
  applied unchanged to the other fold (cross-fit both ways) and to KITTI (front FP/min, `box_for_ttc.py`).
- **Accepted** when, on both held-out folds, FP count decreases with paired session-bootstrap CI95 < 0 AND recall drop
  ≤ 1 point; then delivered as a proposal file for Khang's runtime (no runtime code change by the object side).

## Addendum 2026-10-29, written AFTER the W3 result (so W3b is exploratory, not confirmatory)
- W3 passed its rule for D1 (thresholds pedestrian 0.60, bus 0.35, bicycle 0.60 in both cross-fits; held-out FP −25 % /
  −23 %, pooled recall −0.9 / −0.6 point) but cut pedestrian true positives by 76 % / 69 % and bicycle to 0. The rule
  lacked a per-class guard; for collision warning this is unsafe, so **W3 thresholds are not proposed for the runtime**.
- W3b (exploratory): same search plus a per-class guard (each class keeps ≥ 95 % of its all-0.25 true positives on the
  search fold, `--class-guard 0.05`); reported with the same held-out numbers and per-class table. A runtime proposal from
  W3b needs a new confirmatory check on data not used here (e.g. the future independent CVAT labels, D5 plan).

## Addendum 2026-10-30 (latency guard wording; written AFTER the D1 engine latencies were measured, BEFORE any W2 A73 score)
- Guard 4 said "detector-only TensorRT FP16 engine p95" without fixing which Ultralytics stage time counts. Fixed now,
  by the user's decision: the **total** detector step (preprocess + inference + postprocess, `bench_engine.py` `total.p95`),
  because the collision-warning risk is the object step latency in the pipeline, not the bare forward pass.
- Both readings are reported. D1@960 FP16 (RTX 5060 Ti, idle): inference p95 1.79 ms, total p95 5.65 ms.
  R1 architecture @1280 FP16: inference p95 3.23 ms (> 1.5 × 1.79 = 2.69, would fail), total p95 7.56 ms
  (≤ 1.5 × 5.65 = 8.48, passes). R3 has the D1 architecture at 960, so its latency equals D1's.
- Incidents so far: power loss 2026-10-29 07:19 (+07) in w2_r1_foldA_s17 epoch 5, resumed from last.pt (epoch 4);
  host-RAM OOM kill in the final val of w2_r1_foldA_s43 (all 12 epochs done) -> `--finalize` with workers 2; the
  remaining jobs use WORKERS=2 (data-loader workers, allowed by AGENTS.md; recorded in each args.yaml).

## Addendum 2026-10-31: R5, 5-class fine-tune (written BEFORE any R5 run started)
- Question (user request): on the Vietnam A73 set, does a model fine-tuned without pedestrian and bicycle detect
  motorcycle, rider and vehicles better on the same 5 classes, or does the gain only come from dropping hard classes from
  the score?
- Prior measurement, seen before this rule was written, so it is a post-hoc baseline (B0), not a confirmatory result.
  Dropping the 2 classes from the score only (GT4, 3 seeds, pooled AP as in `seven_class_lib.ap7`):
  D1 fold A 0.449 -> 0.463, fold B 0.436 -> 0.454; D4-7c fold A 0.490 -> 0.499, fold B 0.489 -> 0.504.
  Truth counts on A73: pedestrian 51 + 100, bicycle 9 + 42. Per-class AP of D4-7c: pedestrian 0.14 / 0.18, bicycle 0.00.
- Runs: `w2_r5_fold{A,B}_s{17,29,43}` = D4-7c recipe, only `classes` = [1,2,3,4,6] (rider, car, truck, bus, motorcycle).
  The 10-class head stays. Filtered pedestrian and bicycle boxes become background.
- Schedule: R5 takes the slot of R2 (user decision). R2 is deferred, not cancelled; it stays exploratory and no R2 result
  enters any decision here. The chain stops after the last R3 run, then runs R5.
- Score: AP5 on {rider, car, truck, bus, motorcycle}, predictions and truth of the other classes left out, same pooled AP
  and truth (GT4 + agent verdicts of the new W2 boxes, GT4w2), against D4-7c on the same test fold, paired session
  bootstrap 2000 draws, seed 17.
- **WIN** needs all of:
  1. AP5(R5) − AP5(D4-7c) > 0 on both folds, and CI95 above 0 on at least one fold.
  2. Per-class AP of motorcycle and of rider each drops by at most 1 point on every fold.
  3. BDD val mAP50 on the 5 classes drops by at most 1 point against D4-7c.
  4. KITTI no-harm with the W2 rule (`box_for_ttc.py`, seed 17 of each fold).
  Anything else is **NO-WIN**: the 7-class set stays and the result is recorded as negative.
- Safety cost, always reported, not part of the rule: share of the 151 A73 pedestrian truths that R5 boxes at IoU ≥ 0.5,
  conf ≥ 0.25 under any class. An R5 model gives no separate pedestrian warning; a WIN does not settle that product
  decision by itself, and the report must say so.
- E5 follows the verdict (user decision): NO-WIN keeps 7 classes and G1 0.5673; WIN uses the 5 classes and
  G1' = D1 5-class BDD val mAP50 × 0.5673 / 0.6293, fixed in `plan_locked.json` before training.

## Addendum 2026-11-02: reading of the verdicts (written BEFORE any R1, R3 or R5 A73 score)
Seen so far for these runs: `result.json` on BDD val only. `eval_w2/preds` is empty. No acceptance rule, guard or primary metric changes here.

- **R5 and the runtime.** The R5 verdict sets the E5 class set and nothing else. R5 cannot be accepted by the W2 rule, because that rule needs
  AP7 and R5 has no pedestrian or bicycle output by design. R5 becomes a runtime candidate only with AP5(R5) − AP5(D1) CI95 > 0 in both test
  folds (same bootstrap) and the user's acceptance of the safety cost. `w2_decision.json` records this as `r5_runtime_eligible`.
  `make_pipeline_object.py` packages only a model accepted by the W2 rule.
- **Human check of the W2 verdicts.** Evaluation item 1 points to a blind-sample rule that was never written. Fixed now: 40 tiles of the new W2
  verdicts, `blind_page.py --index <sheets_w2>/index.json --out D:/FA26AI71_d4/d5/blind_w2 --n 40 --seed 17`, scored by `agreement.py`, next to the
  100 tiles of `blind_v1`.
- **Provisional.** Until the agreement exists, every W2 and R5 verdict is written with `provisional: true`. The decision still follows the rule, and
  E5 proceeds on it. If agreement later fails, the report must say which verdicts rest on agent labels.
- **Sensitivity, reported, never decisive:**
  - GT4s and GT3c also for R5.
  - AP at `--min-conf 0.15`, because 1445 of the 1687 GT4 additions cannot be matched at conf >= 0.25 (`small_box/gt4_additions_v1.json`).
  - Leave one session out, on each fold's 11-12 clusters: does the sign of the difference change?
  - R5: bicycle truths too (51), the class of the boxes that match pedestrian and bicycle truths, and how many boxes the pedestrian and bicycle
    head channels still emit at conf >= 0.25.
- CARLA TTC/FCW (evaluation item 5) runs for an accepted model only, and stays reported. With an accepted model, FCW onsets on the 6 A73 clips of the
  small-box study are also re-run, with and without the 34.2 px gate. R2 is not scheduled; it is reconsidered from R1's recall of cars under 25 px.

## Result 2026-11-02 (provisional, `w2_decision.json`, truth GT4w2 = GT4 + 409 agent verdicts on new boxes)
| Test fold | D1 AP7 | R1 AP7 | R3 AP7 | R1 − D1 (CI95) | R3 − D1 (CI95) | R5 − D4-7c AP5 (CI95) |
|---|---|---|---|---|---|---|
| A | 0.4360 | 0.4928 | 0.4801 | +0.0568 [+0.0227, +0.1036] | +0.0441 [−0.0013, +0.0947] | +0.0051 [−0.0038, +0.0227] |
| B | 0.4213 | 0.4799 | 0.4745 | +0.0586 [+0.0410, +0.0935] | +0.0532 [+0.0288, +0.0719] | −0.0042 [−0.0092, +0.0093] |

- **W2: R1 accepted.** BDD7 lowest run 0.3917, KITTI no-harm passes, latency passes on the total reading only (see the 2026-10-30 addendum). R3 fails on fold A.
- **R5: NO-WIN.** AP5 is not above D4-7c on both folds, and motorcycle drops 1.12 points on fold A, rider 1.88 points on fold B. E5 keeps 7 classes, G1 0.5673.
- `r5_runtime_eligible` shows R5 − D1 CI95 > 0 on both folds, which only repeats the D4-7c gain over D1. It has no effect: R5 lost to D4-7c.
- Safety cost: R5 boxes 15-27% of the A73 pedestrian truths under any class, mostly as rider (`r5_cost_v1.json`). Its pedestrian and bicycle channels emit no box at conf >= 0.25.
- Sensitivity: GT3c and GT4w2s keep R1's CI95 above 0 on both folds. Leave-one-session-out flips no sign for R1. **At min-conf 0.15 the R1 gain falls to +0.013 / +0.016 with CI95 spanning 0**, so
  much of it comes from confidence at the 0.25 cut, not from boxes D1 cannot produce. R1's gain over D4-7c is +0.017 [+0.008, +0.038] on fold A and +0.007 [−0.003, +0.030] on fold B.
- CARLA and A73 FCW for R1 run after E5 Part D and are reported separately.

## Data hygiene
No BDD test, no sealed integration test, no embargo frames. KITTI Tracking is only an evaluation set (no KITTI training
in W2). All numbers come from result/score JSON written by the scripts above, with commit and seed.
