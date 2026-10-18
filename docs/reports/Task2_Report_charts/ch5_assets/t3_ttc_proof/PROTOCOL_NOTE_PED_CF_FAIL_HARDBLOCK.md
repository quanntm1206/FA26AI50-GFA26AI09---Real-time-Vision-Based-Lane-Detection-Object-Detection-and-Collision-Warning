# PROTOCOL_NOTE — remaining ped CF-fail hard-block

Updated: 2026-10-18T13:16:37.379913+00:00

## Question
Can offline FCW (A22 / size-prior / rules) save the 3 A22-fail ped14 episodes under locked `reaction_s=1.2`, `brake=1.0`, without new detector training?

## Observed
- No person detections before `phase=cross` on ep006/014/015.
- Warn at first person det: CF avoid False at reaction=1.2 for all three.
- ep006: CF True if reaction≤1.0 at same first-det time (protocol change) or ~0.8s earlier det vs GT-oracle warn.
- ep014: lag≈2.1s vs GT-oracle; CF False even at reaction=0.5.
- ep015: lag≈1.2s; CF only at reaction=0.5.
- brake∈{0.4,1.0} at reaction=1.2 does not open any of the three.

## Verdict
**HARD_BLOCKED (Strong, this pack)** — `results/rie_v2/ped_cf_fail_hardblock_proof.json`

## Out of scope unlocks
- Lower reaction budget (protocol), earlier pedestrian detector/tracker, new CARLA/rain packs, admin GPU clocks for LAT FINAL.
