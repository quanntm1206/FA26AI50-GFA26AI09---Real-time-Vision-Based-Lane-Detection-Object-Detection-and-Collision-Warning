# Amendment 18 (G3): thermal_policy app_v10. FAIL on the 10 Hz gate

Registered in `app_fps_protocol_v1.json` amendment_18 (commit ca8842d) before any run.
- Candidate v10 = v9 with ONE change: the MODERATE headroom step caps at 10 FPS instead of 5 (`ThermalPolicy.v10`, commit 5fda3ff).
- A = the default after G1 (S0; thermal_policy app_v9); B = A + thermal_policy app_v10.

## Run
- A73 on battery, 20 min each on clip 130656, order A1, B1, B2, A2.
- 2026-11-22 12:16–15:54, battery 96 % → 63 %; queue cool-down before each run.
- Runs: `E:/adastest_data/runs/amend12_G3/`. Logs: `E:/week_runs/phone_g3_abba.out`, `phone_a12_G3_abba.log`.
- This time the phone got hot: the runs reached MODERATE, and B reached SEVERE. In G1 (same morning, earlier) the phone never left LIGHT.

## Scores (`score_abba.ps1 -Name G3`, labels a12)

| pos | frame Hz | det Hz | lane Hz | lead_agree | TTC MAE | false | real 560 s | G3 | G4 | top gap | power mW | batt max C | worst thermal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 9.80 | 5.54 | 2.01 | 0.770 | 0.996 | 0 | **0** | 0.939 | 7.95 | 5.3 | 2656 | 38.2 | MODERATE |
| B1 | 8.90 | 5.36 | 1.81 | 0.778 | 1.033 | 0 | 1 | 0.939 | 8.50 | 5.3 | 2581 | 39.5 | SEVERE |
| B2 | 5.75 | 4.33 | 1.01 | 0.801 | 1.144 | 0 | 1 | 0.907 | 11.33 | 10.5 | 2122 | 39.8 | SEVERE |
| A2 | 5.17 | 3.47 | 0.96 | 0.777 | 0.989 | 0 | **0** | 0.925 | 9.48 | 5.3 | 2148 | 39.8 | MODERATE |

## By thermal status
Source: `scripts/phone/thermal_fps_analysis.py`. Output: `D:/FA26AI71_d4/out/amend18/g3_thermal.json` and `.png`. The figure is drawn
by the script from the json (charts as code).

| run | NONE share / Hz | LIGHT share / Hz | MODERATE share / Hz (cap p50) | SEVERE share / Hz (cap p50) |
|---|---|---|---|---|
| A1 | 0.14 / 13.7 | 0.23 / 11.9 | 0.62 / 8.1 (12) | — |
| A2 | 0.09 / 13.4 | 0.13 / 12.4 | 0.78 / 5.2 (5) | — |
| B1 | 0.11 / 13.7 | 0.23 / 12.2 | 0.57 / 8.3 (10) | 0.10 / 2.4 (2.5) |
| B2 | 0.07 / 13.2 | 0.14 / 12.3 | 0.33 / 8.6 (10) | 0.47 / 2.7 (2.5) |

## Gate (amendment 18, B vs A)
| condition | value | result |
|---|---|---|
| frame Hz of every B run >= 10 | 8.90, 5.75 | **FAIL** |
| B keeps the real 560 s onset | 1, 1 | PASS |
| false B <= A | 0 <= 0 | PASS |
| lead_agree B >= A − 0.02 | 0.790 vs 0.774 | PASS |
| power B <= 1.05 A | 2352 vs 2402 mW (mean of runs) | PASS |
| battery max <= 40 C | 39.8 | PASS |

12c does not help: 5.75 is far below 0.95 × 10. **Verdict: FAIL.** The default stays at app_v9.

## Failure mode (observed)
1. **In MODERATE the stack is compute bound at about 8 Hz.**
   - Cap 12 gives 8.1 Hz (A1), and cap 10 gives 8.3–8.6 Hz (B). This matches the prediction in amendment 18.
   - v10 lifts MODERATE+headroom from 5.2 Hz (A2, cap 5) to ~8.5 Hz, but never reaches 10.
2. **v10 heats the phone into SEVERE** (B1 10 %, B2 47 % of the run). There the cap is 2.5 FPS, so B2's mean drops to 5.75 Hz.
   A never reached SEVERE.
3. **The real 560 s warning is lost by the default (A) in both hot runs.** B kept it in both runs.
   - The event is marginal: the lead's minimum TTC in 556–563 s is 2.77 s in A1, 2.28 s in B1, and 2.39 s in G1 A1 (cool phone).
     The warning threshold is 2.7 s.
   - With fewer frames (A1 65 lead rows vs 79 in the cool G1 run), the EKF-h estimate stays just above the threshold.
   - So "keeps 560 s" depends on frame rate. This is a KPI risk for the default under heat. It is not a v10 benefit that can be
     claimed: it is 2 runs on a marginal event.

## Consequences
- **The A73 final KPI (FPS >= 10 and the 560 s warning in every run, including when hot) is NOT met by the default under heat.**
  A1 9.80 Hz and A2 5.17 Hz, with the warning lost in both.
- Amendment 20 was registered (app_v11: detector every 2nd frame at MODERATE+) and **withdrawn before any run**. At ~8 Hz that
  leaves 0.25 s between detections, which breaks the 0.2 s lead-gap rule of amendment 1b (EKF-h max_gap_s 0.25 s, so the lead
  loses its TTC). Next: measure the hot per-frame critical path first, then one candidate that keeps detector gaps <= 0.2 s.
