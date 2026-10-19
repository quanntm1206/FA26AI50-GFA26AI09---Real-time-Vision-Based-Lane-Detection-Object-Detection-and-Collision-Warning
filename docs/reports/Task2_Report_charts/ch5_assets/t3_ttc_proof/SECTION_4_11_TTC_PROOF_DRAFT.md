# 4.11 TTC / FCW proof draft (exp/ttc-proof)

> **Media / frame-cut cookbook:** [MEDIA_PROOF_README.md](MEDIA_PROOF_README.md)  
> Drive pack: `G:\My Drive\ADAS\results\ttc_proof_carla_media\20261019T033940Z\README.md`  
> Use that README for exact figure paths, preview indices, and `t_s` — do not guess frames.

Updated: 2026-10-19 (held-out eval + report freeze)

## Deploy recommendation

**A22** (PED-gated stack + sparse late-only size-prior, thr_size=5.0) at locked **reaction_s=1.2**, brake=1.0.  
Canonical: [A22_DECISION_PACK.md](A22_DECISION_PACK.md), `results/rie_v2/a22_decision_pack_v1.json`.  
Optional enrichment: A22_reinfer overlay ([A22_REINFER_DEPLOY_SNAPSHOT.md](A22_REINFER_DEPLOY_SNAPSHOT.md)) — Moderate, no deploy flip required.

| Metric | Value | Strength |
|---|---|---|
| Ped14 avoid A22 vs A4 | 0.786 vs 0.571 (11/14 vs 8/14) | **Moderate** (McNemar p=0.25) |
| Help/hurt vs A4 | 3 / 0 | Moderate |
| Highway/FA sandwich | identity to A4 | Moderate identity |
| SoftRain/Fog FCW met | sign_holds Established | Established (`sensitivity_met_softrain_v1.json`) |
| Latency yolov10s FINAL | p50=10.93 ms, lock=3105 MHz | Established |
| Held-out epH01–12 A4/A22 | 12/12 vs 12/12; hurt=0 | **Disclose** (saturated regen; not Strong) |
| ep006 residual under A22@1.2 | H3 TTC-band miss; rule search stopped | Established residual |
| AFK10h ped finetune opens ep006 | no; keep A22 | Established-negative |
| Gap register | `remaining_hard_blocks=[]` | hygiene v10 |

## Narrative (claim-disciplined)

1. **Baseline win (Established):** A4 beats A0/A1/A2 on matched-FA protocol with FA and sensitivity gates sealed earlier in the branch.
2. **Ped lift (Moderate):** A22 raises ped14 avoid vs A4 (11/14 vs 8/14, help=3 hurt=0) without breaking highway/FA identity. Do **not** claim Strong (n=14, McNemar p=0.25).
3. **Weather (Established):** SoftRain/Fog FCW met pack shows A4≻A1/A2 sign_holds. Older “Deferred” wording is stale.
4. **Residual (Established):** ep006 remains a residual miss under A22@1.2 + reinfer (mechanism H3). A24 / further ped14 rule search is stopped. ep014/015 reopen under reinfer overlay (Moderate regen).
5. **Train attack (Established-negative):** AFK10h yolov10s finetune did not open ep006 CF@1.2; deploy stays A22@1.2 (no reaction retune).
6. **Held-out disclose:** On 12 schema-compatible held-out PED regen episodes, A4 and A22 both avoid 12/12 with hurt=0 (`PASS_NO_HURT_NO_LIFT_DISCLOSE`). Cells are saturated — report as Disclose/Moderate corpus evidence, **not** a Strong generalization claim.

## Figures (exact cuts — see MEDIA_PROOF_README)

| Fig | File (under Drive `20261019T033940Z\`) | Caption seed |
|---|---|---|
| F1 | `ped_fail/ped_fail_montage.jpg` | Residual / reinfer ped strip |
| F2b | `ped_fail/ep006_PED_ClearNoon_30kmh_0011/preview_1_000041.jpg` | ep006 mid t≈4.1 s (H3) |
| F3a | `ped_fail/ep014_PED_ClearNoon_50kmh_0011/preview_1_000029.jpg` | ep014 mid; reinfer CF open |
| F4a | `ped_fail/ep015_PED_ClearNight_50kmh_0011/preview_1_000030.jpg` | ep015 mid; night CF open |
| F5a | `softrain_fog/ep000_CCRs_SoftRainNoon_30kmh_mkz_2020/preview_1_000030.jpg` | SoftRain Established (CCR, not PED) |
| F6 | `ped_heldout/ped_heldout_montage.jpg` | Held-out regen disclose |

Default single still per episode = `preview_1` (mid). Media = CARLA 0.9.16 Town04 **regen**, not bit-identical.

## Do not claim

- SoftRain/Fog as Deferred (stale)
- A22 Strong / Ped 14/14 offline under lock
- Bit-identical RGB / original lost frames
- A24 solved ep006
- Silent reaction retune
- Strong generalization from held-out 12/12 saturated cells

## Evidence index

- Deploy: `A22_DECISION_PACK.md`, `a22_decision_pack_v1.json`, `a22_stats_harden_v1.json`
- SoftRain: `sensitivity_met_softrain_v1.json`
- Residual: `PROTOCOL_NOTE_EP006_MECHANISM.md`, `ep006_mechanism_decision_pack_v1.json`
- Reinfer: `ped_reinfer_cf_merge_v1.json`, `a22_reinfer_holdout_sandwich_v1.json`
- AFK10h: `afk10h_hybrid_decision_pack_v1.json`
- Held-out: `a22_heldout_ped_eval_v1.json`, `A22_HELDOUT_PED_EVAL.md`, `carla_heldout_ped_v1.json`
- Media: `MEDIA_PROOF_README.md`, `carla_media_upload_latest.json`
- Ledgers: `CLAIMS_MAP.md`, `RIE_LOOP_STATUS.md`, `HARD_BLOCK_RESOLUTION.md`