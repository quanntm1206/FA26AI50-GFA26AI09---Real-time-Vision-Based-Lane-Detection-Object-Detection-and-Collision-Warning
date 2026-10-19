# PROTOCOL_NOTE — ped train v1

Updated: 2026-10-19T03:20:05Z
Status: **EXECUTED in AFK10h hybrid** (see `results/rie_v2/ped_train_v1.json`).

## Hypothesis (H3-aligned)
Fine-tune yolov10s (seed=17) improves distant ped boxes so A22 size-prior TTC enters
[min_ttc=2.2, thr_size=5.0) early enough for CF-avoid at reaction_s=1.2 without hwy/FA regression.

## Locked defaults
- Base: `D:\adas_rtx4060\yolov10s_det\yolov10s_best.pt`
- Seed: 17 / imgsz: 960 / data: BDD det yolo v2 only
- No holdout leak: ep006/014/015 never in train
- Sandwich gates identical to A22 deploy rule

## Do not claim
- Deploy retune of reaction_s away from 1.2
- Strong claim on regen/held-out CARLA alone
