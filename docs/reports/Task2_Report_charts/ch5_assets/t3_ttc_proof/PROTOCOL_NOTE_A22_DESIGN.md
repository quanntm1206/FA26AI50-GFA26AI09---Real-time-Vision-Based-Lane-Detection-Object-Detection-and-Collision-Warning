# PROTOCOL_NOTE_A22_DESIGN

Updated: 2026-10-18T13:13:12.021320+00:00

## Question
Can sparse late-only size-prior (n_risk≤2, all risk TTC < min_ttc) with thr_size=5.0 recover ep005 without hurting A21?

## Mechanism
- ep005: 1 person-risk row at t=7.7 ttc≈0.71; size-prior at t=5.3 ttc≈4.34 (CF useful) but outside A21 thr=3.5 band.
- **v1 negative:** late-only without sparsity hurt A21 on ep002/008/009/011 (dense late risk, A0-avoid without warn).
- **v2:** max_risk_rows=2 + thr_size=5.0 for SIZE_PRIOR_INJECT rows.

## Freeze
thr=3.5, thr_size=5.0, debounce=1, min_ttc=2.2, gate=drop_or_sparse_late_only. Non-PED→A4.

## Holdout
- A22=0.786 vs A21=0.714 vs A4=0.571
- help_vs_A21=1 (ep005), hurt_vs_A21=0; help_vs_A4=3
- highway/FA = A4; established_deployable=True

## Strength
**Moderate** deployable vs A21 (+1 silent). Remaining A22 fails (ep006/014/015) still CF_FAIL under size-prior — perception/timing ceiling.
