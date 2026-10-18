# PROTOCOL_NOTE — A8/A9 design (Heavy48 ped science)

Updated: 2026-10-18T11:02:01.592967+00:00

## Status
A8/A9 are **exploratory arms** in `rules.py`. Not in locked `ttc_proof_protocol_v1.json`. A0–A5 remain locked; A6/A7 unchanged.

## Diagnosis (Heavy48 deep)
On `pass1_ped_test`, 6/16 both-hit episodes are **A4-silent** (`t_warn=None`). Runtime `track_range_risk` often has `broad_class=person` but `fused.range_longitudinal_m=None` (`CUE_DISAGREEMENT_3SIGMA`), so corridor-strict `lead()` never selects → E4/A6/A7 cannot warn. Phase gate alone cannot create warnings.

## Definitions
| Arm | Rule |
|---|---|
| A4 | E4 scale-TTC thr=3.5, lane+corridor-strict (LOCKED) |
| A6/A7 | E4 + GT phase==cross gate (prior; null on ped_dev avoid) |
| **A8** | **Person-lead cue**: among `broad_class` in {person,pedestrian,rider,walker}, take nearest range from fused **or** fallback `ground_contact`/`size`/`box_*` cue; TTC = range / ego_gt_speed; warn if TTC < thr. No phase gate. Default thr=4.5 (tuned on ped_dev). |
| **A9** | Same person-lead cue as A8, but **only emit during GT phase==cross** (suppress approach). Default thr=5.0 (tuned on ped_dev). |

## Locked constraint
Do **not** change A4 threshold or E4 lead_source. A8/A9 are additive.

## Selection rule (ped_dev only)
Maximize avoided; then net McNemar help vs A4; then lower thr. Freeze once; **one** holdout score2 ped14. Negative result still PASS.

## Out of scope
Second annotator A73; CARLA; protocol JSON edits; A4 retune.
