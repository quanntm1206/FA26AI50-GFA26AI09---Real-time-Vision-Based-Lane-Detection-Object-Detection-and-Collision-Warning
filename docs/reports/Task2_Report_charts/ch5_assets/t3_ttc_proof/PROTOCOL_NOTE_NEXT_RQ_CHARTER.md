# PROTOCOL NOTE — next research question charter (no experiments this cycle)

Updated: 2026-10-19  
Branch: `exp/ttc-proof`  
Status: **CHARTER ONLY** — do not run train/rule/reaction changes under this note until a separate plan is approved.

## Why a new RQ

Ped14 offline rule search and A24 are **stopped**. Deploy lock remains **A22 @ reaction_s=1.2**. Remaining scientific room is **not** “open ep006 by retuning reaction” or “another thr_size sweep.”

## Chosen candidate RQ (single)

**RQ-C1 — Tracker / ID stability under FCW onset (ped).**

Does BoT-SORT track-ID fragmentation on person tracks delay or suppress A22 first-warning relative to an oracle single-ID track on the same detections, on ped14 + held-out epH*?

### Mechanism hypothesis

ID switches reset range-KF / streak state inside FCW, pushing warn later into the H3 TTC band (ep006-class residual). If true, fixing tracker continuity could open residual CF without reaction retune.

### Minimal test (future plan only)

| Item | Spec |
|---|---|
| Baseline | Sealed A22@1.2 on existing runtime tracks |
| Intervention | Offline re-ID stitch or single-hypothesis track on person dets only (ablate tracker, keep detector frozen) |
| Metrics | t_warn delta, avoid help/hurt vs A22, FA on fa_test_v2 identity |
| Seeds | deterministic replay; no weight train |
| Stop rule | hurt>0 on ped14 or FA identity break → reject; else Moderate disclose |

### Explicit non-goals

- Ped finetune to open ep006
- A24 / thr_size / reaction_s change
- Claiming Strong from n≤14

## Alternate (parked)

**RQ-C2 — Dual-annotator FA precision** (A73-style) on a fresh FA slice. Parked behind RQ-C1 unless FA becomes the report bottleneck.

## Gate to start experiments

Separate approved implementation plan + RIE row. This charter alone authorizes **documentation only**.