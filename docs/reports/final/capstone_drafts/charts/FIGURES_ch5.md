# Chapter 5 figures (charts/fig_*.py -> data_*.csv -> fig_*.png)

## fig_fps_ladder (16 x 8 cm)
- Caption: Figure 5.1. How much faster did each optimisation step make the app on the A73, and which variants meet the T10 and T15 targets? Mean fps in minutes 0-5 (T15 >= 15) and warn_rate in minutes 5-20 (T10 >= 10, the protocol's `fps_5_20min`) for F0 (CLRNet on CPU) to the shipped F13.
- Data: `data_fps_ladder.csv` (9 variants; mean of 3 valid runs each).
- Sources: `docs/reports/app/app_fps_v1.md#Results` (F0-F12), `#Amendment 2` (F13); gates `app_fps_protocol_v1.json#targets` (T10: fps_5_20min mean of 3 valid runs >= 10; T15: fps_0_5min >= 15). Same numbers as old Table 5.6.
- Left out on purpose: F9 (9.75 / 7.88, in app_fps_v1.md but not in old Table 5.6) and F11U (one run, uncapped, report only). Add F9 to the CSV if the chapter table adds it.

## fig_thermal (16 x 7 cm)
- Caption: Figure 5.2. Does the frame rate hold when the phone is hot? (a) Mean frame rate of the cool runs (12.64 / 12.20 Hz), the hot default runs (9.80 / 5.17 Hz, mostly in thermal status MODERATE) and the six fan runs of OURS (13.50 Hz), against the 10 Hz gate; (b) share of the 20-min run in each Android thermal status for the four hot runs (A = default app_v9, B = candidate app_v10, B failed its gate).
- Data: `data_thermal.csv` (panel a rows and panel b rows; shares as fractions).
- Sources: cool runs `docs/reports/app/final_kpi_v1.md` (G1 A1/A2); hot runs and shares `docs/reports/app/thermal_fps_v18.md` (old Tables 5.7, 5.8); fan runs `docs/reports/final_RP_data/a74_runtime/runtime_74.json#OURS.fps_mean` (13.4958; NAIVE 13.5086 is not drawn).
- Notes: the fan runs are "with fan", compared with no-fan runs only descriptively (`app_fps_protocol_v1.json#amendment_74.addendum_74a.fan`). Cool G1 runs have no per-status shares in the source (stayed at LIGHT or lower), so panel (b) shows hot runs only. Shares of A1 sum to 0.99 (rounding in source).

## fig_gap (16 x 7 cm)
- Caption: Figure 5.3. Where does the PC-to-phone loss in false warnings come from? Waterfall of false warnings per minute from the PC teacher pipeline (0.585) to the phone default (1.637) over the five changes of ladder v28, against the target of 1.0 per minute.
- Data: `data_gap.csv` (v28 steps 0-5; deltas computed from the step values: +0.350, +0.117, +0.351, +0.234, 0).
- Sources: `docs/reports/app/phone_gap_attribution_v28.md` (ladder table and contribution table; old Tables 5.13, 5.14). v27 (`pc_phone_ladder_v27.md`, old Table 5.12) is superseded for attribution: it is not drawn.
- Step 4' (phone default detections + ByteTrack, 1.520) of v28 is not drawn (side branch).

## Disagreements and open points
1. v27 vs v28 (same rungs): L0 0.935 vs step 0 0.585; L1 1.403 vs step 1 0.935. Cause: different scorer (`pc_ttc_kitti.py` vs the app's replayed warning logic). v28 used throughout; rows with the phone's own detections agree (1.637).
2. Old Table 5.14 rounds the deltas (+0.12, +0.35, +0.23); the figure prints deltas rounded to two places from the step values and they match.
3. T10 is named `warn_rate` in the old chapter and `fps_5_20min` in the protocol json; the protocol name is the gate quantity, the figure legend keeps both.
4. Amendment 74: the protocol says run 20261004_082052_OURS was stopped without a fan and excluded, yet `runtime_74.json` lists a 082052 run among the 6 OURS runs (13.577 Hz). The mean 13.50 includes it; excluding it would give about 13.48. Not resolvable from the files.
5. No disagreement found between app_fps_v1.md and old Table 5.6 values; `app_fps_v1.json` was not used.
