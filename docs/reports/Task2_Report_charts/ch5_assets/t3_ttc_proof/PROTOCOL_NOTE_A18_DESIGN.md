# PROTOCOL_NOTE — A18 non-hurt ped stack

Updated: 2026-10-18T12:20:37.405419+00:00

## Research question
Can fusion+corridor+kinematic stack avoid hurting A4 on ped14 when first person-lead TTC is almost always < reaction+1s?

## Hypothesis
Suppressing warns with ttc_k < 2.2 recovers A4 non-inferiority (no CF-hurt on A0-avoid episodes).

## Definition
A17 stack with min_ttc_for_warn = 2.2 (reaction 1.2 + 1.0 brake budget).

## Decision
Non-inferior if A18_rate >= A4_rate and net_help >= 0. Superior remains out of reach per ped_lead_timing_ceiling.json.
