# Research log (val only until the test split is opened)

## 2026-10-08 — R1: G1 vs A (P-day val, n=692) — run outputs/20261007T210114Z_eval_p_day_val
- AbsRel: G1 0.0722 · A hard 0.0681 · A soft 0.0679 (paired vs G1: -0.0043 [-0.0058, -0.0029], better).
- Gain only in 0-30 m bins (10-20: 0.0707 -> 0.0594; 20-30: 0.0624 -> 0.0560). 30-50 / >50 identical: boxes < 48 px get no vehicle type.
- Coverage of vehicle type on train Car: 11622 / 22721 null (box < 48 px).
- Van AbsRel 0.193 -> 0.179 (minibus_van prior H 2.10 m vs car class 1.59 m).
- Hypothesis H-small: running the classifier on smaller boxes (min 24-32 px) extends the gain to 30-50 m,
  because prediction-conditioned priors absorb the classifier's lower accuracy on small crops.
