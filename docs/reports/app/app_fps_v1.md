# app_fps v1: AdasTest FPS on the Galaxy A73 — campaign result

Protocol `docs/reports/app/app_fps_protocol_v1.json` (amendments 1, 1b-1f). Clip `a73_130656_20min.mp4` (sha256 `1d362010…6203`),
battery, 1200 s per run. Round 1 from the old PC; rounds 2-3 (F0-F9, F11) and F12 rounds 2-3 run on 2026-11-13 from the new PC
(handoff of 2026-11-12, removed from the submission tree; see git history). Data `json`: `app_fps_v1.json`; chart `app_fps_v1.png`, both from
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

## Amendment 2: F12L / F13 (lane_smooth v2 + lane spaced by speed)

Runs 2026-11-14 from one APK at `57bdbaa` (tests adastest 269, proto 269, marking 88; `assembleAdastestDebug` exit 0), 3 rounds each,
round 2 reversed (F13 then F12L), battery, 1200 s, cool-down thermal NONE + SKIN ≤ 34 °C for 120 s. 6/6 valid, 0 failed.
Every run has `lanes.csv`; `headless.json` `fps_config`: F12L `lane_smooth v1 / lane_log on / lane_every 0`, F13
`lane_smooth v2 / lane_log on / lane_every speed`. Per-frame G3: `scripts/phone/score_g3_frame.py --crop-top-frac 0.17` (`run.json`
has no `lane_crop_top`, so the registered default), CLRNet-R18 onnx on the PC, onnxruntime 1.20.1. Lane stability:
`scripts/phone/lane_stability.py` (new, descriptive). Numbers: `app_fps_v1.json` key `amendment_2`; chart `app_fps_v1_a2.png`.

![amendment 2: FPS and per-frame G3](app_fps_v1_a2.png)

| | F12 (v1, no lanes.csv) | F12L | F13 |
|---|---|---|---|
| FPS 0-5 min (T15 ≥ 15) | 14.05 | 14.06 | 14.44 |
| warn_rate 5-20 min (T10 ≥ 10) | 12.18 | 11.60 | 12.17 |
| det_rate 5-20 min (≥ 5) | 6.72 | 6.46 | 6.77 |
| lane results / s 5-20 min (R1 ≥ 1.16) | 4.00 | 3.65 | 1.52 |
| G3_frame agree rate, mean (runs) | — | 0.856 (0.858 / 0.854 / 0.854) | 0.843 (0.847 / 0.838 / 0.845) |
| event G3 match vs mainF0_r1 (runs) | 0.50 / 0.50 / 0.33 | 0.50 / 0.33 / 0.00 | 0.00 / 0.67 / 0.33 |
| ego lane lost from one result to the next, left / right | — | 3.1 % / 1.3 % | 3.8 % / 1.8 % |
| far end \|Δ min y\| p90, left / right (px, 1080 high) | — | 68.5 / 40.4 | 42.2 / 28.1 |
| far end jump > 40 px, left / right | — | 19.6 % / 10.2 % | 11.0 % / 6.4 % |

| Gate (as registered) | F12L | F13 |
|---|---|---|
| G3_frame: agree(F13) ≥ agree(F12L) − 0.03 (0.843 ≥ 0.826) | — | **PASS** (−0.012) |
| T10 | PASS | PASS |
| T15 | FAIL | FAIL |
| L3 3/3 | PASS | PASS |
| R1 | PASS | PASS |
| det_rate ≥ 5 | PASS | PASS |
| G5 (lane_backend htp) | PASS | PASS |
| event G3 (reported, replaced by G3_frame for these variants) | FAIL | FAIL |

**Decision.** F13 passes every amendment-2 gate except T15 (14.44 < 15). Amendment 2 sets no absolute agree floor, so the
default does not change here; that needs a user decision.

Notes:
- F13 has fewer lane results (1.52/s vs 3.65/s). So the per-result numbers above cover a longer time between results. Its
  lost-lane rate is after the 400 ms hold, as `lanes.csv` logs the warning lanes.
- F12L warn_rate (11.60) is 0.58 below F12 (12.18). F12 ran from APK `180bc8d` on 2026-11-12/13. F12L ran from `57bdbaa` with
  lane_log on, on 2026-11-14. Which of these causes the gap is not tested here.
- F13 FPS 0-5 min gains only +0.38 over F12L. Lane spacing alone does not reach T15.

## Amendment 3: F0L (CLRNet on the phone, ceiling) + F12S (smoother only)

Runs 2026-11-14 14:31-18:03 from APK `57bdbaa` (same as amendment 2), 3 rounds each, round 2 reversed (F12S then F0L), battery,
1200 s, cool-down thermal NONE + SKIN ≤ 34 °C for 120 s. 6/6 valid, 0 failed. Every run has `lanes.csv`; `fps_config`: F0L
`lane_smooth v1 / lane_log on`, F12S `lane_smooth v2 / lane_log on / lane_every 0`. Scorer unchanged (`score_g3_frame.py
--crop-top-frac 0.17`, same ref cache). An earlier F0L_r1 start (06:55) was stopped by the user before pull; it left no run folder
and was rerun. Numbers: `app_fps_v1.json` key `amendment_3`; chart `app_fps_v1_a3.png`.

![amendment 3: agree, warn_rate, lane stability](app_fps_v1_a3.png)

| | F0L | F12L | F12S | F13 |
|---|---|---|---|---|
| FPS 0-5 min | 5.19 | 14.06 | 13.54 | 14.44 |
| warn_rate 5-20 min (T10 ≥ 10) | 2.67 | 11.60 | 9.88 (8.81 / 8.90 / 11.93) | 12.17 |
| det_rate 5-20 min (≥ 5) | 2.67 | 6.46 | 6.01 | 6.77 |
| lane results / s 5-20 min | 0.97 | 3.65 | 2.67 | 1.52 |
| G3_frame agree, mean (runs) | 0.829 (0.837 / 0.831 / 0.819) | 0.856 | 0.857 (0.862 / 0.859 / 0.851) | 0.843 |
| event G3 match (runs) | 0.00 / 0.17 / 0.00 | 0.50 / 0.33 / 0.00 | 0.50 / 0.17 / 0.33 | 0.00 / 0.67 / 0.33 |
| lost ego lane left / right | 1.5 % / 2.7 % | 3.1 % / 1.3 % | 2.3 % / 1.3 % | 3.8 % / 1.8 % |
| far end jump > 40 px left / right | 7.8 % / 8.2 % | 19.6 % / 10.2 % | 7.8 % / 4.1 % | 11.0 % / 6.4 % |

### default_change_rule (threshold = agree(F0L) − 0.05 = 0.829 − 0.05 = **0.779**)

| Check | F12L | F12S | F13 |
|---|---|---|---|
| agree ≥ 0.779 | PASS (0.856) | PASS (0.857) | PASS (0.843) |
| T10 | PASS (11.60) | **FAIL (9.88)** | PASS (12.17) |
| L3 3/3 | PASS | PASS | PASS |
| R1 | PASS | PASS | PASS |
| det_rate ≥ 5 | PASS | PASS | PASS |
| G5 (htp) | PASS | PASS | PASS |
| **Rule** | **PASS** | FAIL | **PASS** |
| T15 (reported, not in the rule) | FAIL | FAIL | FAIL |

Passing: F12L, F13. Highest warn_rate among them: **F13 (12.17)** → winner by rule. **The app default is not changed in this
commit**; per the amendment the change is its own commit, after the user's go-ahead.

### Attribution (descriptive, no gate)

| Change | lost left | lost right | far jump > 40 px left | far jump > 40 px right | agree | lane results / s | warn_rate |
|---|---|---|---|---|---|---|---|
| F12L → F12S (lane_smooth v2) | −0.8 pt | +0.0 pt | **−11.9 pt** | **−6.1 pt** | +0.002 | −0.99 | −1.72 |
| F12S → F13 (lane spaced by speed) | +1.5 pt | +0.5 pt | +3.3 pt | +2.3 pt | −0.014 | −1.14 | **+2.29** |

The smoother gives the far-end stability. Speed spacing gives the FPS and costs a little stability and agree.

Notes:
- **CLRNet on the phone (F0L) agrees less with CLRNet on the PC (0.829) than the student does (0.86).** The phone runs
  `clrnet800_rfs` on the CPU at about 1 result/s. The PC reference is `clrnet-r18.onnx` on the same frame. A lane result that
  is ~1 s stale on a moving car is compared with the reference at its own `video_ms`, but the RFS weights and the crop path
  also differ. This is not separated here. So the "ceiling" is a phone-path ceiling, not a model-quality bound.
- **F12S thermal.** r1 and r2 (15:15, 15:51) spent 751 / 763 of ~1195 thermal samples in MODERATE, and warn_rate was 8.81 / 8.90.
  r3 (17:42) had no MODERATE and reached 11.93. F12L and F13 (02:14-05:00) had ≤ 193 MODERATE samples. r2 followed F12S r1, not F0L,
  so the heat is not only left over from F0L (which reached SEVERE, 39.6-40 °C). Room temperature was not logged; the afternoon
  runs may be warmer. F12S's T10 FAIL is by the rule as registered.
- F0L fails T10, R1 and det_rate (CLRNet on the CPU), as expected for the old default; it is a ceiling, not a candidate.

## Conclusion

Computed from the values in `app_fps_v1.json` only. Regenerate with `python scripts/phone/app_fps_report.py --conclusion-only --json docs/reports/app/app_fps_v1.json`.

- **T10** (warn_rate 5-20 min ≥ 10), 13 variants with 3 valid runs: PASS **F11, F12, F13, F12L**.
- **T15** (FPS 0-5 min ≥ 15): **failed for all** 13 variants with 3 valid runs. Best: F13 at 14.44.

**Thermal cap.** F11U (uncapped, 1 run, report only) against the capped variants:

| Variant | FPS 0-5 min | warn_rate 5-20 min | FPS gap (F11U minus variant) | warn_rate gap (F11U minus variant) |
|---|---|---|---|---|
| F11U (uncapped, 1 run) | 17.50 | 14.75 | | |
| F11 | 10.93 | 10.27 | +6.57 | +4.48 |
| F12 | 14.05 | 12.18 | +3.45 | +2.58 |
| F13 | 14.44 | 12.17 | +3.06 | +2.58 |

F11U is higher than F11, F12 and F13 on both metrics, and it reaches T15 while no variant with 3 valid runs does. This fits a thermal cap limiting FPS. F11U has 1 valid run, so the table shows no run-to-run spread.

**Default change.** Amendment 3 winner by rule: **F13** (warn_rate 5-20 min 12.17; passing: F12L, F13). The default was changed in a separate commit: see git log: app default = F13.

**Caveat: F12S thermal state.** F12S warn_rate mean 9.88 (below T10). Share of thermal samples in MODERATE per run:

| Run | MODERATE samples | Share | warn_rate 5-20 min |
|---|---|---|---|
| mainF12S_r1 | 751 / 1194 | 62.9 % | 8.81 |
| mainF12S_r2 | 763 / 1195 | 63.8 % | 8.90 |
| mainF12S_r3 | 0 / 1196 | 0.0 % | 11.92 |

3 runs only: an association between thermal state and warn_rate, not a tested cause.

**Not run:** F14 (thermal app_v10, future work).
