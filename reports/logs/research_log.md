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
