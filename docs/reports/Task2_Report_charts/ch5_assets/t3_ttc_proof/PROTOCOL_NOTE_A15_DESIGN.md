# PROTOCOL_NOTE — A15 person GC fusion (G-PED-RUNTIME)

Updated: 2026-10-18T11:52:42.755978+00:00

## Hypothesis
Silent/hurt ped failures stem from `CUE_DISAGREEMENT` dropping fused range on person tracks while `ground_contact` is valid. Preferring GC unlocks corridor lead → E4 can warn earlier.

## Definition
A15 = locked A4 E4 (thr=3.5, lane+corridor-strict) on runtime with **offline** person GC fusion remap (`GROUND_PREFERRED_ON_DISAGREEMENT_OFFLINE`). A4 path unchanged.

## Upstream
`fuse_range_cues(..., prefer_ground_on_disagreement=True)` added for future live runs.

## Established
Holdout ped14: A15_rate >= A4_rate AND (McNemar help p<0.05 OR silent help >=2/6).
