# Artifact index — `exp/ttc-proof`

Paths relative to `docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/`.

| Artifact | Kind | Produced by | Claims |
|---|---|---|---|
| `results/decision_pack_v1.json` | decision pack | derived | C3/C4 + CI + FA CI |
| `results/test_once_real_v1.json` | test-once | phase test | avoid rates, McNemar |
| `results/test_once_by_split_v1.json` | per-split | post-hoc | highway vs ped |
| `results/calibration_real_v1.json` | calib | phase calib | matched-FA thresholds |
| `results/sensitivity_real_v1.json` | sensitivity | phase sensitivity | sign-hold |
| `results/sensitivity_weather_note_v1.json` | weather note | AFK6 | no met-weather cells |
| `results/fa_a4_test_v2_real.json` | FA | phase fa/test | 2.05/10min |
| `results/c1_accuracy_real_v1.json` | C1 | phase c1 | E4 AbsRel / F1 |
| `results/c1_e3_audit_v1.json` | E3 audit | AFK6 | E3 not reportable |
| `results/ped_test_n16_vs_protocol14.md` | ped n audit | AFK6 | 16 vs 14 disclose |
| `results/repro_gate_real_layout.json` | repro gate | phase repro-gate | score2 PASS |
| `results/crash_pack_verify.json` | pack verify | verify_crash_pack.py | MB/nonzero |
| `results/latency_status_v1.json` | latency | AFK6 | NOT_FINAL |
| `AFK_SUMMARY_4060.md` | summary | AFK | narrative |
| `AFK6_SUMMARY.md` | AFK6 closeout | AFK6 | done/deferred |
| `BRANCH_MAP_4060.md` | branch map | AFK | ttc / p2 / lily |

## Outside git (absolute paths)

| Path | Summary |
|---|---|
| `D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016` | Real crash_v2 pack (~600 MB); frames + runtime parallel JSONL |
| `D:\adas_rtx4060\ttc_proof\afk_10h\` | Working artifacts / scripts from AFK sessions |

If `D:\` is missing: decision claims remain readable from `results/*` in git; re-runs need the pack.

## Ops (low disk)

| Artifact | Kind | Produced by | Claims |
|---|---|---|---|
| `DISK_STAGED_WORKFLOW.md` | ops runbook | handoff | A->delete->B on low disk |
| `scripts/stage_data.ps1` | script | handoff | list/plan/cleanup |
