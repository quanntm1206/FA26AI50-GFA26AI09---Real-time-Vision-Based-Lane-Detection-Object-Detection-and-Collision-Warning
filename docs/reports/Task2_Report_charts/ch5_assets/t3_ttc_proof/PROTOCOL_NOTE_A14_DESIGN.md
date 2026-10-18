# PROTOCOL_NOTE — A14 (late-warn suppression)

Updated: 2026-10-18T11:42:59.723666+00:00

## Hypothesis
Hurt mode is CF acting on warns with GT/est TTC < reaction_s=1.2. Suppress those onsets.

## Definition
A11 (GC + cross + decreasing K=3 + debounce=3) **plus** require est TTC >= 1.2 s.

## Selection
ped_dev thr {3.5,4.5,5.0}; one holdout ped14. No A4/A8–A13 retune.
