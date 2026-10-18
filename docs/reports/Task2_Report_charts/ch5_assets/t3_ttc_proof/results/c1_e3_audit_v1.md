# C1 E3 AbsRel audit

## Conclusion

**E3 not reportable** as a primary TTC accuracy metric on this pack.

- E4 AbsRel mean ≈ **0.623** (n=1547)
- E3 AbsRel mean ≈ **3.109** (n=1496)
- Code path uses Kalman on `cues.size.value_m` then `range / -range_rate`.
- Sample episode check: size cue magnitude matches fused longitudinal range → **no m↔cm swap**.
- Action: **document only** (no code fix / no c1 re-run).

See `c1_e3_audit_v1.json` for sample episode ratios and null reasons.
