# app_fps v1: AdasTest FPS on the Galaxy A73 — campaign result

Protocol `docs/reports/app/app_fps_protocol_v1.json` (amendments 1, 1b-1f). Clip `a73_130656_20min.mp4` (sha256 `1d362010…6203`),
battery, 1200 s per run. Round 1 from the old PC; rounds 2-3 (F0-F9, F11) and F12 rounds 2-3 run on 2026-11-13 from the new PC
(`docs/handoff/HANDOFF_20261112.md`). Data `json`: `app_fps_v1.json`; chart `app_fps_v1.png`, both from
`python scripts/phone/app_fps_report.py --summary <DataRoot>/summary/p.json --runs <DataRoot>/runs/main/P --g3-dir <DataRoot>/summary --out docs/reports/app/app_fps_v1.json --png docs/reports/app/app_fps_v1.png`
after `scripts/phone/app_test_summarize.py` and `scripts/phone/score_g3.py --ref mainF0_r1` per run.

![FPS 0-5 min and warn_rate 5-20 min per variant](app_fps_v1.png)

## Results (mean of 3 valid runs; F11U 1 run, report only)

| Variant | FPS 0-5 min | warn_rate 5-20 min | det_rate | T10 (≥ 10) | T15 (≥ 15) | L3 | det_rate ≥ 5 | G5 | G3 match (runs) |
|---|---|---|---|---|---|---|---|---|---|
| F0 | 5.24 | 3.19 | 3.19 | fail | fail | pass | fail | pass | reference (r2 0.50, r3 0.17) |
| F2 | 5.84 | 4.06 | 4.06 | fail | fail | pass | fail | pass | 0.17 / 0.00 / 0.17 |
| F3 | 6.66 | 5.69 | 5.69 | fail | fail | pass | pass | pass | 0.00 / 0.25 / 0.12 |
| F4 | 8.11 | 7.47 | 7.47 | fail | fail | pass | pass | pass | 0.18 / 0.20 / 0.17 |
| F7 | 9.60 | 8.63 | 5.30 | fail | fail | pass | pass | pass | 0.00 / 0.25 / 0.17 |
| F8 | 10.16 | 9.55 | 3.18 | fail | fail | pass | fail | pass | 0.30 / 0.50 / 0.17 |
| F9 | 9.75 | 7.88 | 5.03 | fail | fail | pass | pass | pass | 0.11 / 0.30 / 0.29 |
| F11 | 10.93 | **10.27** | 6.36 | **pass** | fail | pass | pass | pass | 0.12 / 0.29 / 0.27 |
| F12 | **14.05** | **12.18** | 6.72 | **pass** | fail | pass | pass | pass | 0.50 / 0.50 / 0.33 |
| F11U | 17.50 | 14.75 | 7.61 | (1 run) | (1 run) | pass | pass | pass | 0.07 |

28 valid runs, 1 deviation (`mainF3_r1.attempt1`, incomplete: 104 frames; the GPU delegate cache was empty after the reinstall and the
app restarted; the queue's attempt 2 is the counted run). No run had a CRITICAL thermal sample; battery max 39.7 °C (F0_r2).

## Decision (rule as registered, gates not relaxed)

- **No winner by rule.** Every student variant fails G3 (lane events vs the CLRNet reference, gate ≥ 0.90 and 0 VIOLATION lost).
  The rule needs every applicable gate on all runs, so no variant is eligible. **The app default does not change.**
- **T10 met by F11 and F12. T15 met by none** (F12 14.05; F11U shows the hardware reaches 17.5 uncapped).
- Best student by warn_rate: **F12** (12.18), with L3, det_rate and G5 passing on 3/3.
- KITTI FCW non-inferiority (`fcw_kitti`) was **not run**: it applies to a winner only, and the Distance_TTC_v2 checkout it needs is
  not on this machine.

## Caveats

- **G3 reference.** The handoff bundle has no `E_ref_clrnet800` run. G3 here uses `mainF0_r1` (CLRNet RFS, the app default) as the
  reference. That reference only has 6 events, and two more CLRNet runs (F0_r2, F0_r3) match it at only 0.50 and 0.17. So with this
  reference G3 cannot tell a good lane model from a bad one. The FAIL stands by the rule. A G3 with a denser reference (more events, or
  a per-frame lane comparison) would need a protocol amendment before any run.
- **Rounds 2-3 vs round 1.** For F0-F9, warn_rate in rounds 2-3 is lower than round 1 (e.g. F2 5.11 → 3.55 / 3.52, F8 10.87 → 10.06 /
  7.71), with higher battery max (36-40 °C vs 33-35 °C). Round 1 ran on another day and PC; room temperature was not logged. FPS 0-5 min
  moves less. The means mix both, as the protocol prescribes 3 runs per variant.
- **APK signing.** The APKs were rebuilt on the new PC (debug key differs), so AdasTest was reinstalled and the clips restored
  (50 files, sha256 checked). Code and model assets are the registered commits (`180bc8d` F12, `df216d5` F0-F9, `c19b15b` F11).
- **Lane look.** F0-F9 and F11 APKs predate LaneCleaner / LaneSmoother (amendment 1d); their live lanes show the known jagged bars.
  FPS is unaffected (the cleaner is post-processing). F12 uses cleaner v3.
- Stopped runs, not counted and rerun: F0_r3 (charger plugged mid-run), F7_r3 and F8_r3 (user needed the phone).

## Next (plan's extra round, user 2026-11-12)

T15 failed, so per `amendment_1b.extra_round`: one more round choosing from YOLO11n raw-head export, student lane 640x256 retrain,
detector 448x800 distill / 30 epochs, lane every 5-8 with speed propagation — each registered as amendment 2 before its runs. G3 needs a
decision first (see caveat), since no student lane can become the default while it fails.
