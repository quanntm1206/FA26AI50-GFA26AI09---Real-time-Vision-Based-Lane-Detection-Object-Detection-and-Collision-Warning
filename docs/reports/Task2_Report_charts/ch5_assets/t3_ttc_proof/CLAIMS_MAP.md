## Section 4.11 freeze + next RQ charter (2026-10-19T04:27:58Z)

| Claim | Status | Evidence |
|---|---|---|
| Section 4.11 draft freeze | **Done (report-ready draft)** | SECTION_4_11_TTC_PROOF_DRAFT.md |
| Next RQ | **Charter only: tracker/ID stability (RQ-C1)** | PROTOCOL_NOTE_NEXT_RQ_CHARTER.md |
| Deploy | **A22 @ 1.2 KEEP** | unchanged |

---## Held-out epH FCW eval (2026-10-19T04:27:06Z)

| Claim | Status | Evidence |
|---|---|---|
| Held-out A22@1.2 vs A4 (epH01-12) | **PASS_NO_HURT_NO_LIFT_DISCLOSE** | 22_heldout_ped_eval_v1.json, A22_HELDOUT_PED_EVAL.md |
| Rates A4 / A22 | 12/12 / 12/12 (saturated; Disclose) | same |
| Strength ceiling | Moderate / Disclose — **not Strong** | regen n=12 |
| Deploy | **A22 @ 1.2 KEEP** (no flip) | deploy_flip=false |

---## Next roadmap A+B+C sequenced (2026-10-19T04:20:23Z)

| Claim | Status | Evidence |
|---|---|---|
| SoftRain in A22 pack | **Established** (ledger sync) | A22_DECISION_PACK.md, sensitivity_met_softrain_v1.json |
| Next experiment | Held-out epH* FCW under A22@1.2 then §4.11 freeze | this roadmap |
| New RQ | Charter-only after freeze (no ped14 rule search) | pending PROTOCOL_NOTE_NEXT_RQ_CHARTER.md |
| Deploy | **A22 @ 1.2 KEEP** | unchanged |

---## AFK 10h hybrid RESUME (2026-10-19T03:28:19Z)

| Claim | Status | Evidence |
|---|---|---|
| AFK10h overall | **ESTABLISHED_NEGATIVE_TRAIN_KEEP_A22** | `afk10h_hybrid_decision_pack_v1.json` |
| Ped finetune opens ep006 @1.2 | **Established-negative (moderate)** | sandwich gates ep006_cf_open=false |
| Held-out CARLA PED pack | **Observed (12 eps captured)** | `carla_heldout_ped_v1.json` |
| Deploy | **A22 @ 1.2 KEEP** | no reaction retune |

---
## AFK 10h hybrid (2026-10-19T03:20:05Z)

| Claim | Status | Evidence |
|---|---|---|
| AFK10h hybrid overall | **ESTABLISHED_NEGATIVE_TRAIN_KEEP_A22** | `afk10h_hybrid_decision_pack_v1.json` |
| Ped finetune seed=17 H3 attack | see pack | `ped_train_v1.json` |
| Deploy lock | **A22 @ 1.2** | unchanged; no reaction retune |

---

﻿## ep006 mechanism resolved (2026-10-18T16:05:17Z)

| Claim | Status | Evidence |
|---|---|---|
| ep006_PED A22 suppress mechanism | **Established (moderate; H3 TTC band residual)** | `ep006_a22_suppress_trace_v1.json` + `PROTOCOL_NOTE_EP006_MECHANISM.md` |
| A24 single-knob for ep006 | **Rejected / not proposed** | thr_size raises late warn only; CF@1.2 still fails; inject gate not causal |
| ep006 residual under A22@1.2 + reinfer | **Established residual miss** | decision pack `ep006_mechanism_decision_pack_v1.json` |
| Stop ped14 offline rule search (this residual) | **Yes** | P2b |
| Deploy | **A22 @ 1.2 KEEP** | A22_reinfer Moderate optional |

---
## ep006 mechanism RIE start (ledger hygiene) — 2026-10-18T16:00:38Z

| Claim | Status | Evidence |
|---|---|---|
| Offline hardblock ep006/014/015 @1.2 (pre-reinfer tracks) | **Established (strong negative; scoped)** | `ped_cf_fail_hardblock_proof.json` — still true for sealed runtime tracks |
| Offline hardblock ep014/015 @1.2 under reinfer overlay | **Superseded / reopened** | `ped_reinfer_cf_merge_v1.json` — CF opens @1.2 under A22 |
| Offline hardblock ep006_PED @1.2 under reinfer overlay | **Still closed (Observed → mechanism pending)** | A22_t_warn_s=null; raw_warn@2.0 would avoid |
| A22_reinfer overlay deploy pack | **Moderate (optional enrichment)** | `a22_reinfer_holdout_sandwich_v1.json` ped14 13/14 help=2 hurt=0 hwy/FA=A4 |
| SoftRain/Fog met | **Established** | `sensitivity_met_softrain_v1.json` — no expansion this cycle |
| Deploy lock | **A22 @ reaction_s=1.2** | unchanged |

Notes: Do not claim Strong on overlay (regen corpus). SoftRain done this cycle. Next: ep006 A22 suppress gate-trace.

---
## Post-capture CF + SoftRain (2026-10-18)

| Claim | Status | Evidence |
|---|---|---|
| CARLA media SOP (previews+MP4; Drive A) | **Observed (complete)** | `results/rie_v2/carla_media_upload_latest.json` → `G:\My Drive\ADAS\results\ttc_proof_carla_media\20261018T152114Z` |
| N1 reinfer CF merge opens CF@1.2 under A22 | **Established (moderate; PASS_PARTIAL)** | `results/rie_v2/ped_reinfer_cf_merge_v1.json` — ep014/015 open; ep006 no warn |
| N1b A22 reinfer sandwich (partial overlay) | **Established (moderate deployable)** | `results/rie_v2/a22_reinfer_holdout_sandwich_v1.json` — ped14 13/14, help=2 hurt=0, hwy/FA identity |
| SoftRain/Fog FCW met sensitivity (A4≥A1/A2) | **Established (moderate; optional 8-ep pack)** | `results/rie_v2/sensitivity_met_softrain_v1.json` + `optional/runtime_fcw_softrain_fog/` |
| Deploy lock | **A22 @ reaction_s=1.2** | unchanged; N3 train skipped (N1 opened CF) |

Notes: regen RGB fidelity Moderate; SoftRain cells saturated (all arms avoid on n=2/weather) but sign-hold holds; ep006 remains CF-closed under A22.
# Claims map — `exp/ttc-proof`

| Claim | Strength | Evidence |
|---|---|---|
| C3: A4 avoid > A0 on matched-FA test-once | **Established** | `results/test_once_real_v1.json`, `decision_pack_v1.json` |
| C4: A4 ≥ A1 and A2 (Holm) | **Established** | same |
| FA A4 ≈ 2.05 / 10 min on fa_test_v2 | **Established** | `fa_a4_test_v2_real.json` + Poisson CI in decision pack |
| Sensitivity: A4−A1/A2 sign holds on τ×brake grid | **Established** | `sensitivity_real_v1.json` |
| A4 gains are highway-only (ped A4=A0) | **Established** | `test_once_by_split_v1.json` |
| Score2 repro-gate PASS | **Established** | `repro_gate_real_layout.json` |
| E4 AbsRel ~0.62 / F1@3.5s ~0.90 on capture_fcw_v2 | **Moderate** | `c1_accuracy_real_v1.json` (optional pack) |
| A0 “avoid” = pass-1 no-warning kinematics | **Established (semantic)** | `counterfactual.py` + this disclose |
| Ped n=16 vs protocol 14 | **Disclose** | `ped_test_n16_vs_protocol14.md` — protocol unchanged |
| E3 AbsRel as accuracy claim | **Deferred / not reportable** | `c1_e3_audit_v1.json` |
| FINAL detector latency | **Established** (supersedes Deferred row) | `results/rie_v2/latency_status_FINAL_v1.json` p50=10.93; old `latency_status_v1.json` SUPERSEDED |
| Rain/fog weather sensitivity | **Established (moderate; SoftRain pack + WetCloudy proxy)** | ``sensitivity_met_softrain_v1.json`` + WetCloudy; hygiene v10 |
| Tracker P2 promote / Lily identity | **Out of branch** | `BRANCH_MAP_4060.md` |

| A10 ground_contact+cross ped holdout vs A4 | **Negative / not established** | `results/rie_v1/a10_holdout_ped14.json` (A10=0.286, A4=0.571) |
| A73 post-filter F1(D=4) reduces single-labeller FALSE/10min >=30% vs 7.33 baseline (achieved 1.000) | **Established** | `results/rie_v1/a73_filtered_score_rie.json` + `PROTOCOL_NOTE_A73_FILTER_v1.md` (post-hoc onset filter; not dual-annotator; A4 thr untouched) |
| FINAL detector latency (RIE clocks retry) | **Established** (supersedes Hard-blocked) | FINAL stamp after admin unlock; `latency_blocked_rie.json` historical only |

| A11/A12/A13 ped decreasing-GC holdout vs A4 | **Hard-blocked / negative** | `results/rie_v2/g_ped_result.json` (3 arms failed) |
| A73 F2/F3 FAR-precision filter (FALSE/10min<=5.13 & FAR_prec>=0.70) | **Established** | `results/rie_v2/a73_far_precision_score_rie_v2.json` (3.001/10min, FAR_prec=0.857) |

| A14 late-warn suppress vs A4 on ped14 | **Negative on rate; mechanism moderate** | `results/rie_v2/a14_holdout_ped14.json` (hurt 6->2, rate 0.429 vs 0.571) |
| A4>=A1/A2 sign holds on ClearNoon & ClearNight lighting cells | **Established (lighting proxy)** | `results/rie_v2/sensitivity_lighting_clearnight_v1.json` (not rain/fog) |

| A15 person-GC fusion (A4+remap) vs A4 on ped14 | **Not established** | `results/rie_v2/a15_holdout_ped14.json` (A15=0.571, A4=0.571, silent_gain=0) |

| A16 person-GC fusion + ego-corridor prior vs A4 on ped14 | **Not established** | `results/rie_v2/a16_holdout_ped14.json` (A16=0.571, A4=0.571, silent_gain=0) |

| A17 hybrid fusion+ego+kinematic vs A4 on ped14 | **Not established** | `results/rie_v2/a17_holdout_ped14.json` (A17=0.429, A4=0.571, silent_gain=0) |

| Offline ped FCW cannot beat A4 on ped14 given first person-lead TTC ceiling under reaction=1.2 | **Established (negative/hard-block)** | `results/rie_v2/ped_lead_timing_ceiling.json` |
| A18 non-hurt ped stack non-inferior to A4 on ped14 | **Established** | `results/rie_v2/a18_holdout_ped14.json` (A18=0.571, A4=0.571) |
| yolov10s operational latency (unbounded clocks) | **Established (historical operational)** | superseded by FINAL stamp |

## Report draft
- §4.11 narrative: [`SECTION_4_11_TTC_PROOF_DRAFT.md`](SECTION_4_11_TTC_PROOF_DRAFT.md) (Day0 roadmap, 2026-10-18T10:30:28.484161+00:00)

| A6 ped phase-gate vs A4/A0 on score2 ped14 | **Speculative** | `a6_holdout_ped14_v1.json` (A6 rate=0.571, A4=0.571, A0=0.571; not protocol-locked) |
| A4>=A1/A2 sign holds on WetCloudyNoon vs ClearNoon (optional fcw_v2_51) | **Established (moderate; optional pack)** | `results/rie_v2/sensitivity_met_wetcloudy_v1.json` |
| A19 nearest-person kinematic > A4 on ped14 (help=1, hurt=0) | **Established (weak→moderate; n=1 silent)** | `results/rie_v2/a19_holdout_ped14.json` + `PROTOCOL_NOTE_A19_DESIGN.md` |
| A19 alone is not highway/FA safe (min_ttc suppresses car scale warns) | **Established (negative sandwich)** | `results/rie_v2/a19_sandwich_validation.json` |
| A20 PED-gated A19 matches A4 on highway/FA and keeps ped +1 silent | **Established (weak→moderate ped; strong identity non-PED)** | `results/rie_v2/a20_holdout_sandwich.json` + `PROTOCOL_NOTE_A20_DESIGN.md` |
| A21 per-frame size-prior inject hurts A20 on ped14 | **Established (negative v1)** | `results/rie_v2/a21_ped_dev_explore.json` + holdout v1 metrics hurt=4 |
| A21 episode-drop size-prior > A20/A4 on ped14; highway/FA = A4 | **Established (moderate deployable)** | `results/rie_v2/a21_holdout_sandwich.json` + `PROTOCOL_NOTE_A21_DESIGN.md` |
| A22 late-only size-prior without sparsity hurts A21 | **Established (negative v1)** | holdout hurt=4 on ep002/008/009/011 |
| A22 sparse late-only + thr_size=5 recovers ep005; hwy/FA=A4 | **Established (moderate deployable)** | `results/rie_v2/a22_holdout_sandwich.json` + `PROTOCOL_NOTE_A22_DESIGN.md` |
| Offline FCW cannot save A22-fail ep006/014/015 under reaction=1.2 brake=1.0 | **Established (strong hard-block)** | `results/rie_v2/ped_cf_fail_hardblock_proof.json` + `PROTOCOL_NOTE_PED_CF_FAIL_HARDBLOCK.md` |

| FINAL yolov10s latency (clocks locked 3105 MHz) | **Established** | `results/rie_v2/latency_status_FINAL_v1.json` (p50=10.93 ms) |
| SoftRain/Fog FCW sensitivity | **Established (moderate; optional pack)** | ``sensitivity_met_softrain_v1.json``; WetCloudy remains prior proxy |
| A22 deployable ped stack vs A4 | **Established (moderate)** | `a22_holdout_sandwich.json` |
| Offline cannot save A22-fail ep006/014/015 @ reaction=1.2 | **Established (strong negative ceiling)** | `ped_cf_fail_hardblock_proof.json` + v8/v9/v10 hygiene — not an open gap |


| A22 decision pack (deploy Moderate; ceiling Strong negative; LAT FINAL; SoftRain Deferred) | **Established (pack)** | `A22_DECISION_PACK.md` + `results/rie_v2/a22_decision_pack_v1.json` (verify `a22_pack_verify_v1.json`) |


| A22 stats harden (bootstrap CI + LOO on A22-A4 rate; prose Moderate) | **Established (support)** | `results/rie_v2/a22_stats_harden_v1.json` |
| Stretch dry-run SoftRain/RGB readiness | **Observed (ready=false PASS)** | `results/rie_v2/stretch_dry_run_v1.json` + `scripts/try_unblock_when_ready.ps1` |
| Reaction sensitivity @ first-person-det (deploy lock 1.2) | **Disclose** | `results/rie_v2/reaction_sensitivity_disclosure_v1.json` + `PROTOCOL_NOTE_REACTION_DISCLOSURE_v1.md` |
| A23 risk-lag + thr_size neighborhood vs A22 | **Established (negative; keep A22)** | `results/rie_v2/a23_residual_sweep_v1.json` + `PROTOCOL_NOTE_A23_DESIGN.md` |
| SoftRain/Fog FCW capture | **Deferred (SPEC only)** | `PROTOCOL_NOTE_SOFTAIN_FCW_CAPTURE_SPEC_v1.md` + `DATA_REQUEST_SOFTAIN_FCW.md` |
| Ped-earlier det / re-infer | **Deferred (SPEC only; no train)** | `PROTOCOL_NOTE_PED_EARLIER_DET_SPEC_v1.md` + `DATA_REQUEST_PED_RGB_REINFER.md` |

## Phased P0-P4 program (2026-10-18T14:08:32Z)
- Deploy remains **A22** @ reaction_s=1.2, brake=1.0
- A23 sandwich not met -> ESTABLISHED_NEGATIVE_KEEP_A22
- SoftRain tested claim still forbidden until FCW frames.jsonl


| Next all-tracks T0 data gate (ped RGB + SoftRain FCW) | **Observed (blocked awaiting drop)** | 
esults/rie_v2/t0_data_gate_v1.json + refreshed stretch_dry_run_v1.json |
| Ped yolov10s re-infer on ep006/014/015 | **Observed (blocked; no RGB)** | 
esults/rie_v2/ped_reinfer_v1.json |
| Ped train seed=17 to open CF fails | **Deferred (blocked; no RGB eval / no BDD yaml)** | 
esults/rie_v2/ped_train_run_v1.json + PROTOCOL_NOTE_PED_TRAIN_v1.md |
| A22 sandwich recheck after reinfer/train | **Established (keep A22)** | 
esults/rie_v2/a22_sandwich_recheck_v1.json — no new evaluable dets |
| SoftRain/Fog FCW met sensitivity | **Deferred (blocked; no FCW frames)** | 
esults/rie_v2/sensitivity_met_softrain_blocked_v1.json |

## Next all-tracks (2026-10-18T14:27:12Z)
- overall DATA_GATED_KEEP_A22 (
ext_all_tracks_summary_v1.json)
- Deploy remains **A22** @ reaction_s=1.2
- SoftRain not Established; ped train not Established-negative (no run)


| Ped RGB ep006/014/015 gathered via CARLA 0.9.16 Town04 | **Observed (captured; schema-compatible)** | local pass2/.../frames/ + capture_report_reinfer_v1.json |
| SoftRain/Fog FCW pack (8 eps) | **Established (met-eval done)** | optional/capture_fcw_softrain_fog/ + runtime_fcw_softrain_fog/ + sensitivity_met_softrain_v1.json |






