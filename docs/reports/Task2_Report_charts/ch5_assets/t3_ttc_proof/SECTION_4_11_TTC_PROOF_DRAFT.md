# §4.11 TTC / FCW proof draft (exp/ttc-proof)

Updated: 2026-10-18T13:43:14.0483459Z

## Deploy recommendation
**A22** (sparse late-only size-prior + thr_size=5 on PED-gated stack).  
Canonical: [A22_DECISION_PACK.md](A22_DECISION_PACK.md) + esults/rie_v2/a22_decision_pack_v1.json.

| Metric | Value | Strength |
|---|---|---|
| Ped14 avoid A22 vs A4 | 0.786 vs 0.571 (11/14 vs 8/14) | **Moderate** (McNemar p=0.25) |
| Help/hurt vs A4 | 3 / 0 | Moderate |
| Highway/FA sandwich | identity to A4 (gates pass) | Moderate–Strong identity |
| ep006/014/015 offline save | impossible under reaction=1.2 | **Strong negative** |
| Latency yolov10s FINAL | p50=10.93 ms, lock=3105 MHz | Established |
| SoftRain/Fog FCW | Deferred (no FCW frames) | Deferred |
| Gap register | `remaining_hard_blocks=[]` | hygiene v10 |

## Do not claim
- SoftRain/Fog sensitivity Established
- Ped 14/14 under offline FCW
- A22 Strong (n small; p=0.25)

## Evidence index
- Hygiene: `PROTOCOL_NOTE_HARDBLOCK_HYGIENE_v10.md`, `results/rie_v2/hardblock_claim_hygiene_v10.json`
- Ceiling: `ped_cf_fail_hardblock_proof.json`
- FINAL: `results/rie_v2/latency_status_FINAL_v1.json`
- Design/plan: `DESIGN_seal_a22_pack_2026-10-18.md`, `PLAN_seal_a22_pack_2026-10-18.md`
