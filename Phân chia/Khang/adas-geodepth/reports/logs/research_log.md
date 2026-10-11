# Research log (val only until the test split is opened)

## 2026-10-08 — R1: G1 vs A (P-day val, n=692) — run outputs/20261007T210114Z_eval_p_day_val
- AbsRel: G1 0.0722 · A hard 0.0681 · A soft 0.0679 (paired vs G1: -0.0043 [-0.0058, -0.0029], better).
- Gain only in 0-30 m bins (10-20: 0.0707 -> 0.0594; 20-30: 0.0624 -> 0.0560). 30-50 / >50 identical: boxes < 48 px get no vehicle type.
- Coverage of vehicle type on train Car: 11622 / 22721 null (box < 48 px).
- Van AbsRel 0.193 -> 0.179 (minibus_van prior H 2.10 m vs car class 1.59 m).
- Hypothesis H-small: running the classifier on smaller boxes (min 24-32 px) extends the gain to 30-50 m,
  because prediction-conditioned priors absorb the classifier's lower accuracy on small crops.

## 2026-10-08 — R2: all baselines + B (P-day val) — run outputs/20261007T210702Z_eval_p_day_val
- AbsRel: DisNet 0.0591/0.0601/0.0625 (s17/29/43) · B 0.0632/0.0717/0.0756 · A 0.0679 · G1 0.0722 · DAv2 core 0.252 / full 0.270.
- Best baseline on val = DisNet (mean 0.0606). A does not beat DisNet; B is unstable across seeds and worse than A at 20-50 m.
- Signed relative error is small in every bin (|bias| <= 0.04 except 0-10 m) -> error is variance, not bias.
- Val camera differs from train (cy 180.51 / fy 707.05 vs 172.85 / 721.54). B uses absolute pixel features (box_h, y2/img_h, y1/img_h)
  -> learns train-camera specifics; DisNet's features are size ratios only.
- DisNet's far-range edge (>50 m AbsRel 0.03 vs 0.088) comes from using width + diagonal as well as height: averaging three
  pixel measurements reduces box quantisation noise; the size prior uses height only.

### Pre-registered improvements (decided before running; max 3; selection on val only)
- I1 camera-normalised B: features as viewing angles h/fy, w/fx, diag/f, (y2-cy)/fy, (y1-cy)/fy, (xc-cx)/fx + aspect, edge,
  log Z_A, type probs. Rationale: invariance to intrinsics across recording days; (y2-cy)/fy is the ground-contact ray.
- I2 seed ensemble: average the predicted log-residual over seeds 17/29/43 (variance reduction; same for DisNet as fair comparison).
- I3 classifier on smaller boxes (min_box_height_px 24): extends vehicle-type coverage to 30-50 m.
Selection rule unchanged: lowest val AbsRel among {A, B variants, C}; must beat best baseline (DisNet, same treatment) with CI95 < 0.

## 2026-10-08 — R3: I1 / I2 / C (P-day val) — run outputs/20261007T211615Z_eval_p_day_val
- I1 camera-normalised B: AbsRel 0.136-0.154 (much worse). C (B_cam_ens + ground ray): 0.174 (worse).
- Diagnosis: both lean on the vertical position / ground-contact ray ((y2-cy)/fy). It is the strongest cue within the
  train day but does not transfer to another recording day (camera pitch / mounting differ) — the IPM failure mode
  (error ~ Z^2 per pitch error) seen in the literature and in adas-monocular (IPM MAE 6.41 m).
- I2 seed ensemble: DisNet ens 0.0603 (no gain over single seeds 0.0591-0.0625).
- B pixel s17 is far better than every other method at 0-10 m (AbsRel 0.037 vs DisNet 0.074) but unstable across seeds.

### Ruling: research budget extended beyond 3 (user goal: iterate until better). Selection stays on val only; the test
split is still opened exactly once; every variant tried is listed in the report (multiple-comparison caveat).
- I4 "shape" residual: geometric anchor Z_A + intrinsics-normalised size/shape only (log h/fy, log w/fx, log diag/f,
  aspect, edge, type probs) — NO vertical-position feature. Rationale: keep DisNet's multi-measurement advantage
  (width + diagonal average out pixel quantisation), keep the type-aware anchor, be invariant to fx/fy across days
  (DisNet normalises by image size, i.e. carries a ~2 % bias when fy changes 721 -> 707), drop the non-transferable ray.
- I3 (classifier >= 24 px) evaluated with A and I4.

## 2026-10-08 — R4: I4 shape residual + I3 classifier >= 24 px (P-day val)
- runs: outputs/*_eval_p_day_r4_val (type probs >= 48 px) and outputs/*_eval_p_day_r4_min24_val (>= 24 px)
- B shape (48): s17/s29/s43 0.0524/0.0496/0.0519, ens 0.0506; vs DisNet ens -0.0098 [-0.0136, -0.0058].
- B shape (24): s17/s29/s43 0.0514/0.0477/0.0492, ens 0.0488; vs DisNet ens -0.0115 [-0.0148, -0.0081].
- A (24) 0.0647 vs A (48) 0.0679: the classifier on 24-48 px boxes still helps (30-50 m bin 0.0763 -> 0.0675).
- B shape beats DisNet in every bin except >50 m (0.032 vs 0.029).

### Final selection (fixed BEFORE opening test)
- FINAL (research claim): B shape, 3-seed ensemble, vehicle-type probs on boxes >= 24 px  [label b_shape_ens_24].
  Ensemble chosen over the best single seed (s29) to avoid selecting on val noise.
- DEPLOYABLE under the frozen handoff runtime (classifier only on boxes >= 48 px): b_shape_ens_48.
- Baseline for the paired claim: DisNet 3-seed ensemble (strongest baseline on val). Also reported: G1, A, DAv2, B pixel, B camera, C.
- Variants tried on val in total: A soft/hard, A24, B pixel x3, B camera x3 + ens, B shape x3 + ens (x2 settings), C, DisNet x3 + ens.
