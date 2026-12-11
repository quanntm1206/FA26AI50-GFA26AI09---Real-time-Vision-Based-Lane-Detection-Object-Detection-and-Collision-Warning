# final_RP_data: result data for the capstone report (state 2026-11-26)

Copied by `scripts/ext75/collect_final_data.py`. `MANIFEST.json` gives each file's source path on the owner's PC, its sha256 and size.
The methods and the registered rules are in `docs/reports/app/app_fps_protocol_v1.json` (amendment_74, amendment_75 + addenda 75a-75e,
prototype_v2_alerts + addenda). Code is on this branch: `scripts/ext75/`, `scripts/phone/`, `apps/android/`.

| Folder | What | Produced by |
|---|---|---|
| `a75_scores/` | `score_reviewed_b3.json`: final A73 scores with all owner labels (addendum 75h). `score_full.json`: all 983 labels, clusters 501-984 with the unreviewed second-labeller labels (addendum 75e), kept for sensitivity. `score_half1.json`: first 500 only. `*_c2k_score.json`: comma2k19 radar-label scores. `LYNE_PHONE_runtime.json` | `scripts/ext75/score_all.py`, `c2k_score.py`, `lyne_phone_collect.py`; read a table with `summarize_score.py` |
| `a75_phone_bench/` | on-device latency (A73, ORT CPU) of the other projects' models: VCA yolov10n, SDI YOLOX-nano, UFLD v1 CULane, LDRN depth; 2 passes x 3 runs x 300 inferences | `scripts/phone/run_level3_bench.ps1 -Jobs ...` |
| `a75_lyne_phone_runs/` | Lyne-ADAS L1 on the A73, 6 segments: perf.csv (fps, stage ms, thermal), meta.txt (tier, backend, config), host_power.csv | `apps/android/lynebench`, `scripts/phone/run_lyne_phone.ps1` |
| `a75_labels/` | owner labels of the blind page (half 1 owner, half 2 second labeller, merged full), private cluster -> system maps, supplementary batches b2 / b3 | `scripts/ext75/label_blind.py`, `label_supplement.py` |
| `a75_sbs_clips_index/` | index of the 80 side-by-side comparison clips (videos stay on the owner's PC / Drive) | `scripts/ext75/sbs_render.py` |
| `a74_runtime/` | OURS vs NAIVE on the phone, 6 segments: fps, p95, thermal, battery | `scripts/phone/compare_score.py` |
| `demo_v2/` | recorded 120 s demo of prototype v2 alert tiers: alert timeline with owner labels, run logs | `scripts/phone/pick_demo_windows.py`, `run_demo.ps1`, `demo_readme.py` |

## Status (updated 2026-12-11)
- Clusters 501-984 were reviewed by the owner (addendum 75f) and batch b3 was labelled (addendum 75h); the label file of batch b2
  (4 clusters) is empty. The final scores
  are `a75_scores/score_reviewed_b3.json` and `a76_scores/score_a76b.json`. `score_full.json` (unreviewed second half) and
  `score_reviewed.json` (without b3) are kept for the sensitivity rows only.
- Agreement of the owner's review with the second labeller is in `a75_labels/agreement_75f.json`: label kappa 0.99, valid-threat kappa 0.07
  (owner y = 71, labeller 2 y = 3).
- x75_0060 has no label in either half.
- `MANIFEST.json` was written on Windows. For 16 text files its sha256 is that of the CRLF version, so it does not match a checkout with
  LF line ends; convert the line ends before comparing.
- Error groups of invalid labels were not exported before 2026-11-26 (page bug, fixed in f08dd094); the columns will appear in the re-export.
- Videos (demo recordings, side-by-side clips, label clips) are not in git.
