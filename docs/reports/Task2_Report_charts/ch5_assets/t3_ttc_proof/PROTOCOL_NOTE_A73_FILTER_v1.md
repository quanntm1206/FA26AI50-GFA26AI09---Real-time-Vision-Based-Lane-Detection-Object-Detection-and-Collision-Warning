# PROTOCOL_NOTE — A73 post-filter v1 (RIE)

Updated: 2026-10-18T11:15:41.778443+00:00

## Status
Post-hoc onset filter on existing single-labeller pack. Does **not** change A4 thr or FCW runtime. No second annotator.

## Baseline
FALSE/10min = 7.3346 (`labels_test_a73`). Target Established: <= 5.1342 (>=30% reduction) and TRUE_HAZARD stays 0.

## Research snapshot
See `results/rie_v1/a73_filter_research.json` (FAR=18/22 FALSE).

## Filter family (pre-registered)
Drop onset from FA tally if:
- F1: `duration_frames <= D`
- F2: `duration_frames <= D` AND `lead_source_used == corridor`
- F3: `ttc_scale_s < T` AND `duration_frames <= D`

Tune D in {1,2,3,4} and T in {1.0,1.5,2.0} only on the busiest clip as dev; freeze one rule; apply once to full test.

## Metric
Recount FALSE among kept onsets; /10min uses same total minutes. TRUE_HAZARD among kept must stay 0.
