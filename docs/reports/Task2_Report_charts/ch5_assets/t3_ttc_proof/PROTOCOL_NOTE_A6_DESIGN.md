# PROTOCOL_NOTE — A6/A7 design (dev arms)

Updated: 2026-10-18T10:33:06.842250+00:00

## Status
A6/A7 are **exploratory arms** implemented in `rules.py`. They are **not** in locked `ttc_proof_protocol_v1.json`. Do not rename A0–A5.

## Definitions
| Arm | Rule |
|---|---|
| A4 | E4 scale-TTC thr=3.5, lane+corridor-strict (LOCKED) |
| **A6** | E4 + **GT phase==cross gate** on PED (non-PED = A4). Default thr=3.5; holdout uses **frozen thr=3.5** from ped_dev |
| **A7** | Same phase gate as A6 but default thr=5.0 (more sensitive); explored on ped_dev only |

## Why (from Day1)
Ped test: 10/16 both A0&A4 avoid; **6/16 both hit with A4 silent**. Phase gate alone cannot create warnings; higher thr during cross (A6/A7 sweep) targets silent misses on ped_dev.

## Frozen for holdout (Day3)
```json
{
  "arm": "A6",
  "threshold": 3.5,
  "selected_on": "pass1_ped_dev",
  "rule": "max avoided, then net McNemar help vs A4, then lower thr"
}
```
Selection on `pass1_ped_dev` only. **No retune after seeing ped_test holdout.**

## Holdout plan
Compare A0, A4(thr=3.5), A6(frozen thr), A5 on score2 ped n=14 episodes only.

## ped_dev exploration outcome
On pass1_ped_dev (n=16): A0 avoid≈0.50, A4/A6/A7 avoid=0.00 across thr∈{3.5..6.0} despite warnings on all episodes (late CF brake). Frozen A6 thr=3.5 still used for holdout as **design confirm / possible negative result**, not because thr shopping improved avoid on dev.
