# AFK SUMMARY - RTX 4060 (TTC proof)

Updated: 2026-10-18T08:00:52.238517+00:00 (AFK6 refresh)  
Branch worktree: `D:\wt_ttc_proof` (`exp/ttc-proof`).  
Data local: `D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016`.

**Start here if you are a new agent:** [`BRANCH_README.md`](BRANCH_README.md) → [`CLAIMS_MAP.md`](CLAIMS_MAP.md) → [`ARTIFACT_INDEX.md`](ARTIFACT_INDEX.md).

## Outcomes (Established)

### Matched-FA TTC A0–A5 (REAL crash_v2)
- Calib: FA FOLLOW pool `fa_test_v2` + recall on pass1_*_dev
- Test-once n=50 (highway_test 34 + ped_test **16**; protocol lists ped_test_n=14 — see `results/ped_test_n16_vs_protocol14.md`)
- Avoid rates (Clopper CI in `decision_pack_v1.json`): A0=0.48 · A1=0.28 · A2=0.28 · A3_E1=0.24 · A3_E3=0.34 · **A4=0.70** · A5=0.86
- **C3 A4>A0**: true (McNemar p≈7.4e-3)
- **C4 A4≥A1,A2**: true (Holm p≈3.9e-5)
- Sensitivity 6 cells (τ∈{0.8,1.2,1.6} × brake∈{0.4,1.0}): **A4 advantage sign holds**
- FA A4 on fa_test_v2: **6 false / 29.3 min → 2.05 per 10 min** (Poisson CI95 0.75–4.45)
- C1 on optional capture_fcw_v2 (51 eps): E4 AbsRel≈0.62; F1@3.5s≈0.90; **E3 AbsRel≈3.1 not reportable** (`c1_e3_audit_v1.md`)
- Repro-gate score2: **PASS**; A4 replay auto-run when layout ready

### A0 semantics (disclose)
- A0 warning series is always False (no system).
- “Avoided” under A0 = analytic `predict_outcome(..., t_warn=None)` using pass-1 gap≤0.5 m kinematics — **not** a braking oracle. See `PROTOCOL_NOTE_A0A5_MAPPING.md`.

### Per-split avoid
| Arm | Highway (n=34) | Ped (n=16) |
|---|---:|---:|
| A0 | 0.412 | 0.625 |
| A4 | **0.735** | 0.625 |
| A5 | 0.794 | 1.000 |

A4 gains are **highway-only** in this pack; ped A4=A0.

### Tracker P2 / Lily
- See [`BRANCH_MAP_4060.md`](BRANCH_MAP_4060.md) — code lives on other branches.

## Deferred
- FINAL latency (clocks unlocked) — `results/latency_status_v1.json`
- Meteorological weather cells (ClearNight≠rain/fog) — `sensitivity_weather_note_v1.json`
- Push remote; CARLA; A73 full tiles; Lily identity

## Report
- §4.11 draft: [`SECTION_4_11_TTC_PROOF_DRAFT.md`](SECTION_4_11_TTC_PROOF_DRAFT.md) (2026-10-18T10:30:28.484161+00:00)
