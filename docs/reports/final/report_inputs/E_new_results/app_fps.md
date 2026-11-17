# App FPS campaign on the A73 (T10 / T15), amendments 2 and 3

Report target: chapter VI.1.5 (speed). Also feeds V.1.1 (models per deployment).

Evidence files in this folder:

- `app_fps_protocol_v1.json`: the registered protocol with amendments 1, 1b-1g, 2 and 3 (copy of `E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json`).
- `app_fps_v1.json`: the results. **Not copied yet**, see "Pending copies" in `README.md`. Source: `E:/wt_app_test/docs/reports/app/app_fps_v1.json`.

Citation form: `app_fps_v1.json -> key path`. Every number below comes from that file unless a different file is named.

## Setup in one paragraph

Device: Samsung SM-A736B (A73), Snapdragon 778G (`app_fps_protocol_v1.json -> goal`). Each variant runs 3 times for 1200 s on the same clip
(`a73_130656_20min.mp4`), on battery, after a cool-down (`run_conditions`). `n_valid` is 40 runs (`app_fps_v1.json -> n_valid`).
One attempt was kept as a deviation: `mainF3_r1.attempt1`, flagged `incomplete` (`-> deviations`).

Targets (`app_fps_protocol_v1.json -> targets`, amended by `amendment_1 -> rates`):

- T10: `warn_rate_5_20min` mean >= 10. `warn_rate` is processed frames per second (rows of `metrics.csv`) in minutes 5-20.
- T15: `fps_0_5min` mean >= 15.
- Gates are never relaxed to reach a target (`targets -> rule`).

The goal text of the protocol says `fps_5_20min`. Amendment 1 redefines the T10 rate as `warn_rate`. Use `warn_rate` in the report.

## Table T10 / T15 (3 runs per variant, means)

Source for every row: `app_fps_v1.json -> variants.<variant>` keys `fps_0_5min_mean`, `warn_rate_5_20min_mean`, `det_rate_5_20min_mean`, `T10`, `T15`, `gates.det_rate`.
"Adds" comes from `app_fps_protocol_v1.json -> variants` and the amendments.

| Variant | Adds (protocol) | FPS min 0-5 | Warn rate min 5-20 | Det rate min 5-20 | T10 | T15 | det_rate gate (>= 5) |
|---|---|---|---|---|---|---|---|
| F0 | baseline: CLRNet RFS lane on CPU, detector 544x960 fp16, thermal policy `app` | 5.24 | 3.19 | 3.19 | fail | fail | fail |
| F2 | student lane on GPU | 5.84 | 4.06 | 4.06 | fail | fail | fail |
| F3 | F2 + replay pipeline | 6.66 | 5.69 | 5.69 | fail | fail | pass |
| F4 | F3 + thermal policy v8 | 8.11 | 7.47 | 7.47 | fail | fail | pass |
| F7 | F4 + adaptive detector schedule | 9.60 | 8.63 | 5.30 | fail | fail | pass |
| F8 | F4 + fixed detector every 3rd frame (control of F7) | 10.16 | 9.55 | 3.18 | fail | fail | fail |
| F9 | best of F4 / F7 + OpenCL backend | 9.75 | 7.88 | 5.03 | fail | fail | pass |
| F0L | F0 + lane log (control for lane scoring) | 5.19 | 2.67 | 2.67 | fail | fail | fail |
| F11 | F7 with the student lane on the Hexagon HTP | 10.93 | 10.27 | 6.36 | **pass** | fail | pass |
| F12 | F11 + thermal policy v9 + lane cleaner / smoother | 14.05 | 12.18 | 6.72 | **pass** | fail | pass |
| F12L | F12 + lane log (control) | 14.06 | 11.60 | 6.46 | **pass** | fail | pass |
| F12S | F12 + lane smoother v2, lane every 0 | 13.54 | 9.88 | 6.01 | fail | fail | pass |
| **F13** | F12 + lane smoother v2 + lane every ~3 m of travel | **14.44** | **12.17** | 6.77 | **pass** | fail | pass |
| F11U | F11 uncapped thermal policy, **1 run, report only** | 17.50 | 14.75 | 7.61 | pass | pass | pass |

Rounded to 2 decimals from the unrounded JSON values.

Other gate results (`variants.<v>.gates`): L3 (safety) passes for every variant. G5 (lane backend) passes for every variant.
The event-based G3 fails for every variant, including the CLRNet baseline F0 (see "Why G3 was replaced" below).

Variants in the protocol but absent from `app_fps_v1.json -> variants`: F1, F5, F6, F10, F14.
F5 was dropped before any run: the 448x800 detector reached BDD val mAP50 0.5427, below the pilot threshold 0.560 and the gate 0.5673
(`app_fps_protocol_v1.json -> amendment_1.results_before_amendment.F5_detector_448x800`).
`app_fps_v1.json -> conclusion.not_run` lists `F14: thermal app_v10, future work`.
Note: amendment 1g defines F14 as "F12 + detector 448x800". The two descriptions of F14 differ. Use the JSON wording and do not describe F14 as a detector variant.

## Conclusion block (from `app_fps_v1.json -> conclusion`)

- T10 passes for F11, F12, F13 and F12L (`conclusion.targets.T10.pass`). F12S fails T10.
- T15 fails for every variant that has the full 3 runs (`conclusion.targets.T15.pass` is empty, `failed_for_all` is true).
  The best is F13 with 14.44 FPS in minutes 0-5 (`conclusion.targets.T15.best`).
- Thermal cap: F11U, the uncapped version of F11, reaches 17.50 FPS and warn rate 14.75 with one run (`conclusion.thermal_cap`).
  Compared with F13 the differences are +3.06 FPS and +2.58 warn rate (`conclusion.thermal_cap.vs.F13`).
  One run is not enough to call it a stable result. It suggests that the thermal caps, not the pipeline, limit T15 in these runs.
- F12S thermal samples (`conclusion.f12s_thermal`): runs r1 and r2 spent 62.9 % and 63.8 % of samples in thermal state MODERATE and had warn rates 8.81 and 8.90.
  Run r3 had no MODERATE samples and a warn rate of 11.92. The JSON note says: 3 runs only, an association, not a tested cause.
  So F12S failing T10 is probably a thermal artefact, not proof that the smoother v2 slows the app.
- Not run: F14 (`conclusion.not_run`).

## Amendment 2: why G3 was replaced by a per-frame score

Reason (`app_fps_protocol_v1.json -> amendment_2.why`): the event-based G3 compares lane events with only 6 reference events from `mainF0_r1`.
Two reruns of the same CLRNet baseline match that reference at 0.50 (`mainF0_r2`) and 0.17 (`mainF0_r3`)
(`app_fps_v1.json -> variants.F0.runs[*].G3.match_rate`). A gate that the baseline itself fails cannot separate good lanes from bad ones.
The gate threshold is 0.9 (`G3.gate_rate`). One reference event, VIOLATION_SOLID_RIGHT at 279260 ms, is listed in `lost_violation_events` for every run except `mainF0_r2`.
That includes `mainF0_r3`, a rerun of the baseline.

The new score, `G3_frame` (`amendment_2.G3_frame`): for each lane result, compare the ego-lane pair of the phone with CLRNet-R18 run on the PC for the same video frame.
A side agrees when the mean horizontal distance is <= 0.04 of the image width. A frame agrees when both sides agree.

Rule of amendment 2: mean agree rate of F13 >= mean agree rate of F12L - 0.03.

Result (`app_fps_v1.json -> amendment_2`):

| Variant | Agree rate (mean of 3 runs) | Lane results per s, min 5-20 | Far-end jump > 40 px, left | Far-end jump > 40 px, right |
|---|---|---|---|---|
| F12L | 0.8556 | 3.65 | 0.196 | 0.102 |
| F13 | 0.8435 | 1.52 | 0.110 | 0.064 |

Keys: `variants.F12L / F13 -> agree_rate_mean, lane_rate_5_20min_mean, far_jump_left_gt40_mean, far_jump_right_gt40_mean`.

- Difference F13 - F12L = -0.0121 (`decision.F13_minus_F12L`). The margin is -0.03, so non-inferiority passes (`decision.G3_frame_noninferiority` true).
- F13 passes every other gate (`decision.F13_all_gates` true). T15 still fails.
- `decision.default_change` is false. Note in the JSON: "no absolute agree floor is registered; a default change needs a user decision".
- Event G3 still fails for both (`variants.*.gates.event_G3` false). It stays reported only.

## Amendment 3: ceiling, default-change rule and winner

Why (`amendment_3.why`): amendment 2 had no absolute floor for the agree rate, and F13 changes two things at once (smoother v2 and lane spacing by speed).
Amendment 3 adds two controls:

- F0L: CLRNet through the app vs CLRNet on the PC. It measures the ceiling any lane model can reach on this clip through the app.
- F12S: F12 + smoother v2 only. F12L -> F12S isolates the smoother. F12S -> F13 isolates the speed spacing.

Default-change rule (`amendment_3.default_change_rule`), fixed before F0L was measured: a student lane variant may replace the default only if, over its 3 runs,
mean agree >= mean agree(F0L) - 0.05, T10 passes, L3 passes 3/3, R1 passes, det_rate >= 5, and G5 passes. Among passing variants the highest warn rate wins.

Numbers (`app_fps_v1.json -> amendment_3`):

- Ceiling: `ceiling_F0L_agree` = 0.8293. Threshold: `threshold` = 0.7793.
- F0L itself fails T10, R1 and det_rate (`variants.F0L.gates`): warn rate 2.67. Its thermal samples are mostly SEVERE (742, 826 and 788 samples in the three runs, `variants.F0L.thermal_samples`).

| Candidate | Agree rate | Warn rate 5-20 | Checks | Result |
|---|---|---|---|---|
| F12L | 0.8556 | 11.60 | all pass | pass |
| F12S | 0.8574 | 9.88 | T10 fails (9.88 < 10) | fail |
| F13 | 0.8435 | 12.17 | all pass | pass |

Source: `amendment_3.candidates.<v>` keys `agree_rate_mean`, `warn_rate_5_20min_mean`, `checks`, `pass`.

- Winner by rule: **F13** (`amendment_3.decision.winner_by_rule`; `conclusion.default_change.winner_warn_rate_5_20min_mean` 12.17).
- `decision.default_change_in_this_commit` is false: the JSON commit only records the result.
- The app default was then changed to F13 in its own commit, `1bf02b9` (given in the task spec; `conclusion.default_change.note` says "see git log: app default = F13"). Check the hash in `git log` before it goes into the report.

Attribution, descriptive only, no gate (`amendment_3.attribution`):

| Step | Far-end jump > 40 px, left | Far-end jump > 40 px, right | Agree rate | Lane results per s | Warn rate |
|---|---|---|---|---|---|
| F12L -> F12S (smoother v2) | -0.119 | -0.061 | +0.0018 | -0.99 | -1.72 |
| F12S -> F13 (speed spacing) | +0.033 | +0.023 | -0.0139 | -1.14 | +2.29 |

Reading: the smoother accounts for most of the drop in far-end jumps. Spacing lane results by travelled distance raises the warn rate by 2.29
but gives back part of the jump gain and costs 0.0139 agree. The warn-rate change of the smoother step (-1.72) is confounded with F12S thermal state (see above).

## Suggested paragraphs for VI.1.5

Paragraph 1 (campaign and targets).
We measured speed on a Samsung A73 by replaying a 20-minute drive clip in real time, three runs of 1200 s per variant, on battery, with a cool-down before each run.
Two targets were registered before any run: a warning rate of at least 10 per second over minutes 5 to 20 (T10), and at least 15 frames per second over the first five minutes (T15).
The baseline, with a CLRNet lane model on the CPU, reached 5.24 FPS in the first five minutes and a warning rate of 3.19.

Paragraph 2 (what moved the numbers).
Each change was added in a fixed order. Moving the lane model to a UFLDv2 student on the GPU raised the warning rate from 3.19 to 4.06. Overlapping frame conversion with inference raised it to 5.69, and a thermal policy based on thermal headroom raised it to 7.47.
Running the detector on every second or third frame raised the FPS further, but a fixed schedule (F8) dropped the detector rate to 3.18 per second, below the registered minimum of 5, so it failed the detector-rate gate.
Moving the student lane model to the Hexagon HTP (F11) reached T10 for the first time, with a warning rate of 10.27. Raising the thermal caps (F12) brought it to 12.18.

Paragraph 3 (final configuration and T15).
The final configuration F13 adds smoothing of lane results and spaces lane inference by travelled distance. It reached 14.44 FPS in the first five minutes and a warning rate of 12.17, passed the safety gate on all three runs, and passed T10.
T15 was not reached by any variant. The best result, 14.44 FPS, is 0.56 below the target.
A single uncapped run of F11 reached 17.50 FPS, which suggests that the thermal caps limit the capped runs. We report this as one run, not as a tested effect.

Paragraph 4 (lane quality gate).
The original lane gate compared lane events with a reference run. It could not tell good lanes from bad ones, because two reruns of the baseline matched the reference at only 0.50 and 0.17.
We replaced it with a per-frame comparison against CLRNet-R18 on the PC (amendment 2). The CLRNet model running through the app agrees with its PC copy on 0.829 of frames (F0L).
This is the ceiling on this clip. F13 agrees on 0.843 and passed the rule agree >= ceiling - 0.05. F13 had the highest warning rate among the passing variants, so it became the app default.

Paragraph 5 (limits).
All numbers come from one 20-minute clip recorded on one phone, and from three runs per variant. The F12S result is confounded with the thermal state of the phone.
The per-frame agree rate measures agreement with CLRNet, not correctness on labelled lanes.

## Items to check before the text goes into the report

- The unit of `lane_p50_ms` in `variants.<v>.runs[*]` is not defined in the file. Do not quote it as lane inference time. For lane inference time use `phone_vs_pc_models.json` (23.11 ms p50 for the HTP student, see `phone_vs_teacher.md`).
- The T10 name in the protocol goal says `fps_5_20min`, while the JSON and amendment 1 use `warn_rate_5_20min`.
- F14 has two definitions (see above).
