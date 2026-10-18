# HEAVY48_STATUS

Start UTC: 2026-10-18T10:48:01.146635+00:00  
Closeout UTC: 2026-10-18T11:06:28.950943+00:00  
Branch: `exp/ttc-proof` @ `D:\wt_ttc_proof`  
Window: 48h AFK continuous

| Block | Status | Notes |
|---|---|---|
| A Setup | DONE | free~22GB; crash verify ok; gh_auth=False |
| B Matched-FA rerun | DONE | C3/C4 True; delta 0 vs AFK6; no retune |
| C FA remeasure | DONE | fa=2.0455/10min CI=[0.7506457682355174, 4.452093416767734] |
| D Latency | DONE | stamp=NOT_FINAL; clocks_lock_ok=False; yolov10s p50=10.137 ms |
| E Ped heavy | DONE | A8 thr=3.5 frozen; holdout A8=0.286 vs A4=0.571 (negative; no retune) |
| F A73 | DONE | tiles 8/8; singlepass FA~7.33/10min; 2nd annotator OUT |
| G Closeout | DONE | MERGE_REVIEW_NOTE + compare URL |

## OVERALL
**HEAVY48 COMPLETE** (latency NOT_FINAL by clocks; ped A8 negative holdout accepted; A73 singlepass only).

## Gates
- pytest `test_ttc_proof.py`: **11 passed**
- repro-gate overall: **True**
- decision_pack_rerun C3=True C4=True
- FA remeasure CI present: yes
- latency_status_48h: **NOT_FINAL**
- A73 inventory+singlepass: present
- DISK_STAGE_LOG: appended for tile verify/stage

## PR
- gh_auth_ok: False
- compare (open as draft PR): https://github.com/quanntm1206/FA26AI71-vision-adas/compare/object/machines-light-medium-heavy-20261003...exp/ttc-proof?expand=1
- Do **not** merge machine-1/2/3 from this PR — see MERGE_REVIEW_NOTE.md
