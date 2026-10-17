# TTC proof status

Offline research only — not a real-vehicle safety system.

## Blockers
- CARLA crash pass-1/pass-2 + runtime outputs **not on Drive** as of 2026-10-17.
  Upload slot: `G:/My Drive/ADAS/results/crash_v2_20261016/` (see UPLOAD_REQUIRED.md).
- CARLA 0.9.16 **not installed** on this laptop (16 GB RAM, ~26 GB free on D:).
  P6 closed-loop confirmation deferred per protocol contingency (analytic-only).

## What is runnable now
- Pre-registered protocol: `ttc_proof_protocol_v1.json`
- Package: `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/`
- Synthetic dry-run of A0–A5 + matched-FA + sensitivity + C1
- Repro gate against locked `crash_summary_v2.json` score re-aggregation
- CCD pilot prep (copy subset locally)

## Decision rule
See protocol `decision_rule`. Synthetic results do **not** accept/reject C1–C4.
