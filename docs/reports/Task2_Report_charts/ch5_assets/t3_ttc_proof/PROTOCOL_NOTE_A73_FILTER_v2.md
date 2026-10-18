# PROTOCOL_NOTE — A73 filter v2 (FAR-precision)

Updated: 2026-10-18T11:29:27.391352+00:00

## Status
Post-hoc F2/F3 only (not F1). Complements Established F1 raw-rate cut.

## Criteria Established
FALSE/10min <= 5.1342 AND FAR_precision_among_dropped >= 0.70 AND TRUE_HAZARD kept == 0.

## Families
- F2: duration_frames <= D AND lead_source_used == corridor
- F3: ttc_scale_s < T AND duration_frames <= D
Tune D in {1,2,3,4}, T in {1.0,1.5,2.0} on busiest clip only; one-shot full.
