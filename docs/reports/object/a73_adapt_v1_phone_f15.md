# a73_adapt_v1 phone gate: F15 (F13 + detector X1 = D-d seed 17)

Protocol `docs/reports/object/a73_adapt_v1.json` gate `phone`: T10, L3, det_rate >= 5 on 3 runs, **speed only** (clip session 20261004_130656 is in fold A of D-d).
Runs 2026-11-19 on Galaxy A73, battery, clip `a73_130656_20min.mp4`, 1200 s, queue `scripts/phone/run_app_test_queue.ps1 -Group P -Variants F15 -Rounds 3` (commit 2a3b108),
installed AdasTest APK of 2026-11-14 (amendment 3 build; release APK could not be installed: signature mismatch). run.json: det_variant `544x960_fp16_dd`, sha256 `d830bc82…5f8f`.
Data: `E:/adastest_data/runs/P/F15_r{1,2,3}`; numbers from `app_test_summarize.pc_metrics` + `app_fps_report.l3`.

| Run | FPS 0-5 min | warn_rate 5-20 min | det_rate 5-20 min | L3 | CRITICAL samples | battery max C |
|---|---|---|---|---|---|---|
| F15_r1 | 14.36 | 13.99 | 7.80 | pass | 0 | 33.7 |
| F15_r2 | 14.34 | 13.96 | 7.72 | pass | 0 | 33.7 |
| F15_r3 | 14.39 | 14.05 | 7.81 | pass | 0 | 33.2 |
| mean | 14.36 | **14.00** (>= 10) | **7.78** (>= 5) | 3/3 | | |

**Verdict: phone gate PASS.** Reference F13 (D-b detector, amendment 3): FPS 0-5 14.44, warn_rate 12.17 (other session, room heat confound noted there), so the D-d detector costs no speed.

Deviation: a first F15_r1 (00:24) ran with TikTok active in the background; it was stopped and kept as `F15_r1.aborted_tiktok_20261119` (fps_5_20 13.82), not counted.

## Parity A/C/D (re-run 2026-11-19 02:35 on the same installed APK, bdd_val330, `push_bench.ps1 -Stage parity`, scored by `score_group_d.py` -> `docs/reports/app/group_d_v1_r2.json`)

| backend | phone mAP50 | replica mAP50 | A dmAP (<= 0.01) | C dP / dR (<= 0.02) | D box match (>= 0.95) | verdict |
|---|---|---|---|---|---|---|
| gpu | 0.5865 | 0.5897 | 0.0032 | 0.0010 / 0.0007 | 0.9949 | pass |
| cpu | 0.5881 | 0.5897 | 0.0016 | 0.0012 / 0.0007 | 0.9945 | pass |

Same values as the 2026-11-11 run (`docs/reports/app/group_d_v1.json`). **a73_adapt_v1: X1 (D-d) passes keep_bdd, a73_gain, parity and phone.**
