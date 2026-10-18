# PROTOCOL_NOTE_A19_DESIGN

Updated: 2026-10-18T12:37:22.104361+00:00

## Question
Does nearest-person kinematic TTC (not corridor-lead gated), with GC fusion and min_ttc=2.2, produce silent ped avoid vs A4 without hurt?

## Mechanism hypothesis
A17/A18 used `fcw_scale.lead` after ego-bin force; first useful person on ep007 appears at t=6.1s (ttc_k≈2.42) but A17 onset was 6.6s → CF miss. Nearest-person removes lead-gate delay.

## Design
- Explore: ped_dev thr∈{3.5,4.5,5.0} × debounce∈{1,2}; choose max (noninferior, help, −hurt, −thr, −deb).
- Freeze: thr=3.5, debounce=1, min_ttc=2.2.
- One holdout: ped14 (same list as A18).
- No A4 thr retune.

## Holdout result
- A19 rate=0.643 vs A4=0.571
- help_n=1, hurt_n=0, silent_gain=1 (ep007)
- established_superior=True (rate>A4, hurt=0, help≥1)

## Strength
**Weak→Moderate**: single discordant help on n=14; no McNemar significance claimed. Mechanism matches ceiling probe. Remaining 5 A4-fail mostly TOO_LATE/NO_PERSON.
