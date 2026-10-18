# PROTOCOL_NOTE — hard-block claim hygiene v10

Updated: 2026-10-18T13:37:28.1361513Z

## Question
Are SoftRain/Fog and ped CF-fail 3eps still *blocking* hard-blocks that must be solved before report claims, or are they already answered/deferred?

## Decision rule
- If CLAIMS_MAP marks a weather cell **Deferred**, do not list it as `remaining_hard_blocks`.
- If a ped ceiling has **Established (strong negative)** evidence under locked protocol, close as negative result; keep A22 as deployable positive claim.
- SoftRain/Fog FCW remains a stretch only if new data arrives (`DATA_REQUEST_SOFTAIN_FCW.md`).

## Verdict
| Item | Resolution |
|---|---|
| G-LAT FINAL | CLOSED_FINAL (Established) |
| G-WX lighting + WetCloudy met | CLOSED (Established) |
| SoftRain/Fog FCW | DEFERRED_OUT_OF_CORPUS |
| ped ep006/014/015 offline save | CLOSED_AS_NEGATIVE_ESTABLISHED |
| Deploy stack | A22 |

## Evidence
`results/rie_v2/hardblock_claim_hygiene_v10.json`
