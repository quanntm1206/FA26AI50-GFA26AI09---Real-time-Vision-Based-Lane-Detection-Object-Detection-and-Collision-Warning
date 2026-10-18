# AFK SUMMARY — RTX 4060 (TTC proof + P2 + backlog)

Window: 2026-10-17T17:05Z → ~2026-10-18T07:35Z (+5h follow-on).  
Branch worktree: `D:\wt_ttc_proof` (`exp/ttc-proof`).  
Data local: `D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016` (603 MB robocopy).

## Outcomes (Established)

### Matched-FA TTC A0–A5 (REAL crash_v2)
- Calib: FA FOLLOW pool `fa_test_v2` + recall on pass1_*_dev
- Test-once n=50 (highway_test 34 + ped_test 16)
- Avoid rates: A0=0.48 · A1=0.28 · A2=0.28 · A3_E1=0.24 · A3_E3=0.34 · **A4=0.70** · A5=0.86
- **C3 A4>A0**: true (McNemar)
- **C4 A4≥A1,A2**: true (Holm p≈3.9e−5)
- Sensitivity 6 cells (τ∈{0.8,1.2,1.6} × brake∈{0.4,1.0}): **A4 advantage sign holds**
- FA A4 on fa_test_v2: **6 false / 29.3 min → 2.05 per 10 min** (matches locked score2 FA=6)
- C1 on optional capture_fcw_v2 (51 eps): E4 AbsRel≈0.62; F1@3.5s≈0.90
- Repro-gate score2: **PASS**

Artifacts: `afk_10h/artifacts/ttc_proof_real/` and `docs/.../t3_ttc_proof/results/*_real*.json`

### Tracker P2 (selection 0000–0010)
- **KEEP tracking_protocol_v2** — no challenger promotes
- Ped HOTA: baseline 0.462 · ocsort 0.422 · deep_ocsort 0.440 · botsort_reid 0.4635 (IDF1 fails)
- Latency p50 ms: baseline 22.4 · ocsort 14.7 · deep_ocsort 95.9 · botsort_reid 21.2

### Other backlog
- CCD E4 pilot: crash before 13/20; normal FA≈42/10min (lead_time semantics buggy — not C4)
- Synth power: n=34 power≈0.47; n=96≈0.94 under planning effect
- A73 blind pack partial (8/32 tiles)
- Latency yolov10s NOT_FINAL (clocks unlocked)
- Lily identity still unresolved (round 2 note)

## Code fixes made for real packs
- `find_stem`: also look under `parallel/` (crash_v2 layout)
- `phase_calib` / `phase_test` / `phase_sensitivity` / `phase_c1`: prefer real crash_v2 when ready
- `boxmot_track`: conf=0.25 + DeepOcSort reid wiring (P2)
- stats: McNemar power curve helpers + expanded synth fixtures

## Not done / deferred
- FINAL latency (needs locked GPU clocks on AC)
- CCD lead_time bugfix
- A73 full tiles + second annotator κ
- Report-split P2 0011–0020 (selection negative → stop)
- DA2-small weights for full parallel latency
- Push to remote (explicitly not done)

## Per-split avoid (post-hoc)
| Arm | Highway (n=34) | Ped (n=16) |
|---|---:|---:|
| A0 | 0.412 | 0.625 |
| A4 | **0.735** | 0.625 |
| A5 | 0.794 | 1.000 |

A4 gains are **highway-only** in this pack; ped A4=A0. Disclose in §4.11.
