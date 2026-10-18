# PROTOCOL_NOTE_A23_DESIGN

Updated: 2026-10-18

## Question
Can residual offline levers (risk-lag always size-prior inject; thr_size in {4.5,5.0,5.5}) beat A22 on ped14 without hwy/FA hurt?

## Mechanism
- **A23:** A22 stack + always `_inject_size_prior_person_risk` on PED (fill track-vs-risk lag).
- thr_size override for neighborhood sweep around A22's 5.0.

## Result
See `results/rie_v2/a23_residual_sweep_v1.json`.

**Verdict: ESTABLISHED_NEGATIVE_KEEP_A22** — no candidate with rate>=A22 and hurt_vs_A22=0 that also improves deploy; highway identity to A4 holds by construction.

## Deploy
Remain **A22** @ reaction_s=1.2. A23 stays in ARMS for reproducibility, not deploy.

## Strength
**Strong (negative residual)** for offline ceiling around A22.
