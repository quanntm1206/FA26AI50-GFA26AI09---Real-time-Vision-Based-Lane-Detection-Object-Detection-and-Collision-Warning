# PROTOCOL_NOTE — A10 design (RIE ped)

Updated: 2026-10-18T11:14:36.507613+00:00

## Status
Exploratory arm. Not in locked protocol. A0–A5 locked. A8/A9 frozen (no retune after negative holdout).

## Postmortem summary
See `results/rie_v1/a8_fail_postmortem.json`: hurt=5, help=1, same_ok=3, same_hit=5.

## Definition A10
Person-lead cue **ground_contact only** (skip frame if missing; no size/box fallback); PED emit only when GT `phase==cross`; debounce>=2; TTC = ground_contact_range / ego_gt_speed; warn if TTC < thr.

## Selection (ped_dev only)
Grid thr in {3.5, 4.5, 5.0}; max avoided, then net McNemar help vs A4, then lower thr. Freeze once; **one** holdout ped14.

## Established criteria
Holdout A10_rate >= A4_rate AND (McNemar net help with p<0.05 OR silent-hit subset avoid gain >=2/6 vs A4).

## Out of scope
A4 retune; A8 retune; protocol JSON; CARLA; train.
