# Tracker P2 status

Branch: exp/tracking-p2  
Updated: 2026-10-18T10:36:48.354900+00:00

## Decision
**KEEP 	racking_protocol_v2** â€” no challenger promotes on selection 0000-0010.

## Ped HOTA (selection)
| Method | HOTA | Latency p50 ms |
|---|---:|---:|
| baseline BoT-SORT | 0.462 | 22.4 |
| OCSORT | 0.422 | 14.7 |
| DeepOcSort | 0.440 | **95.9** |
| BoT-SORT+ReID | 0.4635 | 21.2 |

DeepOcSort: HOTA not enough to promote; **+74 ms** vs baseline â†’ **latency DQO fail**.

## Next
- Do not run report-split 0011-0020 after negative selection.
- See also latency_status_v2.json on exp/ttc-proof.

