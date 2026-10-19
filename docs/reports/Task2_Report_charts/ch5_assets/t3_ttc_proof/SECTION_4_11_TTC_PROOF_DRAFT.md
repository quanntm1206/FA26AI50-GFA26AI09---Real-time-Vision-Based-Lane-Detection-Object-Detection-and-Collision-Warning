# 4.11 TTC / FCW proof draft (exp/ttc-proof)

> **Media / frame-cut cookbook:** [MEDIA_PROOF_README.md](MEDIA_PROOF_README.md)  
> Drive pack: `G:\My Drive\ADAS\results\ttc_proof_carla_media\20261019T033940Z\README.md` (run id `20261019T033940Z`).  
> Use that README for exact figure paths, preview indices, and `t_s` — do not guess frames.  
> **Stale note:** older copies of this draft marked SoftRain/Fog as **Deferred**; that is outdated. Current claim is **Established** (`results/rie_v2/sensitivity_met_softrain_v1.json`). Frame picks: MEDIA_PROOF_README claim map + figure catalog.

Updated: 2026-10-19 (media proof README + SoftRain Established)

## Deploy recommendation
**A22** (PED-gated stack + sparse late-only size-prior, thr_size=5.0).
Canonical: [A22_DECISION_PACK.md](A22_DECISION_PACK.md), `results/rie_v2/a22_decision_pack_v1.json`.

| Metric | Value | Strength |
|---|---|---|
| Ped14 avoid A22 vs A4 | 0.786 vs 0.571 (11/14 vs 8/14) | **Moderate** (McNemar p=0.25) |
| Help/hurt vs A4 | 3 / 0 | Moderate |
| Bootstrap CI (A22-A4 diff) | see `a22_stats_harden_v1.json` | Disclosure only |
| Highway/FA sandwich | identity to A4 | Moderate identity |
| ep006/014/015 offline save @ reaction=1.2 | impossible | **Strong negative** |
| Latency yolov10s FINAL | p50=10.93 ms, lock=3105 MHz | Established |
| SoftRain/Fog FCW | **Established** (met sign_holds; see `sensitivity_met_softrain_v1.json`) | Established — older “Deferred” wording in this draft is stale |
| Gap register | `remaining_hard_blocks=[]` | hygiene v10 |

## Do not claim
- SoftRain/Fog as **Deferred** (stale; now Established)
- Ped 14/14 under offline FCW
- A22 Strong (n=14; p=0.25)

## Evidence index
- Pack: `A22_DECISION_PACK.md`, `a22_decision_pack_v1.json`, `a22_pack_verify_v1.json`
- Stats: `a22_stats_harden_v1.json`
- Ceiling: `ped_cf_fail_hardblock_proof.json`
- FINAL latency: `latency_status_FINAL_v1.json`
- Stretch dry-run: `stretch_dry_run_v1.json` via `scripts/try_unblock_when_ready.ps1`
