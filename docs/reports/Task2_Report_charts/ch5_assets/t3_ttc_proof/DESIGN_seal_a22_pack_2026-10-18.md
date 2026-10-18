# Design: ttc-proof hardblock seal + A22 evidence pack

Date: 2026-10-18  
Branch: `exp/ttc-proof` (worktree `D:\wt_ttc_proof`)  
Skills: brainstorming + ml-cpv-research  
Status: Approved by repeated user directive to implement (Approach 1)

## 1. Problem

RIE gap register reports `remaining_hard_blocks=[]` (closure v10), but:
- SoftRain/Fog and ped-14/14 cannot be opened offline (no FCW SoftRain frames; no ped RGB).
- Deploy claim A22 is Moderate and scattered across JSON; §4.11 / CLAIMS still risk stale NOT_FINAL wording.
- Uncommitted hygiene + FINAL latency artifacts need sealing.

## 2. Goal

Improve *report-ready* evidence without inventing data or changing locked protocol.

Success criteria:
1. One docs commit sealing hygiene v10 + FINAL latency + DATA_REQUEST* + scripts.
2. Single A22 decision pack: rates/CI, McNemar vs A4, sandwich gates, fail-episode cards (ep006/014/015) with strength caps.
3. §4.11 + CLAIMS_MAP point at pack; SoftRain stays Deferred; ped ceiling stays Established-negative.

## 3. Non-goals

- Train / re-infer without RGB
- CARLA SoftRain capture
- reaction_s / A4 threshold retune
- New rule arms A23+
- Claiming SoftRain tested or ped 14/14 solved

## 4. Architecture (units)

| Unit | Responsibility | Inputs | Outputs |
|---|---|---|---|
| U1 Ledger seal | Commit existing hygiene/FINAL/docs | working tree diffs | git commit --trailer "Co-authored-by: Cursor <cursoragent@cursor.com>" |
| U2 A22 pack builder | Assemble + compute display fields from existing JSON | `a22_holdout_*.json`, `ped_cf_fail_hardblock_proof.json`, FINAL latency stamp | `results/rie_v2/a22_decision_pack_v1.json` + `A22_DECISION_PACK.md` |
| U3 Narrative sync | Update §4.11 + CLAIMS row for pack | U2 outputs | markdown updates |
| U4 Verify | Assert remaining_hard_blocks=[]; pack fields present | closure + pack | `a22_pack_verify_v1.json` |

## 5. Scientific constraints (ml-cpv)

- **Observed:** A22 11/14 vs A4 8/14; help_vs_A4=3 hurt=0; McNemar p=0.25 (n_discordant=3).
- **Established (Moderate):** deployable sandwich identity hwy/FA; not Strong (small n, p=0.25).
- **Established (Strong negative):** ep006/014/015 offline CF ceiling under reaction=1.2.
- **Deferred:** SoftRain/Fog FCW.
- Do not upgrade strength in prose beyond JSON.

## 6. Data flow

```
a22_holdout_sandwich.json ─┐
a22_holdout_ped14.json    ─┼→ build_a22_decision_pack.py → a22_decision_pack_v1.json
ped_cf_fail_hardblock_*.json┘                              → A22_DECISION_PACK.md
latency_status_FINAL_v1.json ─→ pack.latency_final
gap_register_closure.json ───→ pack.gap_status
```

## 7. Error handling

- Missing input JSON → fail build (no silent empty pack).
- If sandwich gates false → pack marks `deployable=false` (should not happen on current artifacts).

## 8. Testing

- Script exits 0; pack has required keys; `remaining_hard_blocks==[]`.
- Markdown contains p=0.25 and "Moderate" / "not Strong".

## 9. Self-review

- No TBD placeholders.
- Scope = one plan (ledger + pack + narrative).
- SoftRain not claimed Established.
