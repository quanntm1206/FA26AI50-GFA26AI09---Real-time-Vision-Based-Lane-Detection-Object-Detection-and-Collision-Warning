# PROTOCOL_NOTE — ped train v1

Updated: 2026-10-18T14:26:35Z
Status: **DEFERRED / BLOCKED** until ped RGB exists for holdout eval (and BDD pack for mix).

## Hypothesis
Fine-tune yolov10s (seed=17) advances first person-det on ep006/014/015 enough for CF-avoid at reaction_s=1.2 without highway/FA regression vs A22.

## Locked defaults
- Base: `D:\adas_rtx4060\yolov10s_det\yolov10s_best.pt`
- Seed: 17
- No holdout leak: ep006/014/015 never in train
- Sandwich gates identical to A22 deploy rule

## Why not run now
- ped `frames/` absent → cannot measure CF@1.2 success metric
- BDD det yaml not found on known work dirs → cannot build person-rich mix

## Do not claim
- Train Established-negative without a completed run+sandwich
- Deploy retune of reaction_s away from 1.2
