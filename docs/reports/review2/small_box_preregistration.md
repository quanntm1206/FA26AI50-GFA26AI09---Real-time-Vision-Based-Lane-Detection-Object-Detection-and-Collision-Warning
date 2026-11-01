# Small-box study: pre-registration (2026-11-01)

Status: **exploratory**. The FAR counts below were seen before this rule was written, so nothing here is confirmatory.
Results never change the W2/R5 decisions in `w2_w3_preregistration.md`; they are reported as sensitivity only.

## Question
Should a box that is too small be ignored, and at which layer: scoring, the warning rule, or training?
Prompted by `runtime/horizon.py:23,63`, which skips cars under 20 px when estimating pitch but keeps them in the pipeline.

## Known before measuring
- A73 (fy 1278 px, 1920x1080): a 1.5 m car is 1278*1.5/d px, so 25 px = 77 m, 20 px = 96 m.
- Required detection range (E2, VN TT 38/2024): 50 km/h 44 m, 60 km/h 56 m, 80 km/h 86 m.
  A fixed cut must stay <= 34 px for 60 km/h and <= 22 px for 80 km/h.
- A73 FCW false onsets, FAR category: 49/86 (clips 105903, 111903, 130656), 18/32 (clips 082052, 092055, 124656).
- D4 loses far cars: car recall under 25 px is 0.90 for D1 and 0.70 for D4.1 on fold B (E2).

## Hypothesis (speculative)
Dropping small boxes from the detector is the wrong layer. Keep them for tracking and block only the warning onset:
1 px of jitter on a 20 px box is a 5% scale error, while TTC 3 s over 0.3 s is only a 10% scale change.

## Measurements
Cut values C in {16, 20, 25, 32, 48} px on box height, in original image pixels.

1. Size table on GT4 (descriptive): precision and recall by height bin and class for D1 and D4-7c, 3 seeds, conf >= 0.25.
2. Scoring (sensitivity only, never replaces AP7): truths under C become ignore regions; a prediction under C with no
   match is dropped; AP7 recomputed. Any gain is arithmetic, like baseline B0 of R5.
3. Warning gate replay on saved logs, no new inference. The lead height comes from `track_frames.jsonl` by frame and
   `lead_track_id`. A frame warns only when the lead box height is >= C. An original onset is **suppressed** when no
   frame of its warning run reaches C, and **delayed** by the frames lost otherwise. It keeps its original label.
4. TTC noise by box height on KITTI, using existing `box_for_ttc.py` output.

A73 has no ego-speed input in these logs, so `h_min(v) = fy*1.5/d_req(v)` is evaluated only where speed exists (CARLA).
On A73 only fixed cuts are replayed.

## Selection rule
Dev: A73 clips 105903, 111903, 130656 (86 labelled onsets) and CARLA `crash_dev_*`.
Test, once, after C is committed: A73 clips 082052, 092055, 124656 (32 labelled onsets) and `crash_fa_test_v2`.

Propose a gate at the smallest C that meets all of these on dev:
- FAR onsets fall by >= 50%.
- CARLA: no episode warned before becomes unwarned.
- CARLA: median warning lead time falls by <= 0.2 s.
- C <= 34 px.

Then report the same numbers on test without changing C. Always report UNCLEAR onsets suppressed: some may be real.
If no C qualifies, record a negative result. The runtime is not changed in this study; a passing C is a proposal only.

## Consequence for labelling
The selected C (or 25 px, the KITTI Moderate level on the benchmark website, if none) sets the GT5 labelling rule: objects at or above C get a box, smaller
ones get an ignore region. Training with small boxes as ignore is left to D5 as an ablation.

## Limitations stated in advance
- A73 onset labels come from one labeller (Claude, LLM), and A73 clips contain no TRUE_HAZARD onset.
- A gate that cuts false warnings on A73 cannot show safety on real data; only CARLA tests missed warnings.
- Logs were produced by the Oct 2026 pipeline with `yolov8s`, not by W2 or R5 models.

## Result of the rule above (dev, 2026-11-01)
No C qualifies: C = 32 cuts FAR 24/49 = 49% (rule: >= 50%), C = 48 cuts 71% but exceeds 34 px. Negative, test data not opened.
Not relaxed to 34 px afterwards. GT5 uses 25 px.

## Addendum 2026-11-01, written after the dev result above and before measuring it
Why: FAR onsets reach 120 px, and the 2 largest inspected are a truck and a motorcycle at distance. Pixel height mixes object
size and distance, and the FAR label means "distant, no hazard", not "tiny box".

Hypothesis (speculative): gating on estimated range separates FAR better than raw pixels.
Range = fy * H / h with H: car 1.5 m, truck/bus/train 3.2 m, motorcycle/rider/bicycle/pedestrian 1.6 m.
Equivalent to the same replay on class-normalised height (`--class-norm`). Candidates D: 96, 77, 56, 40 m.

Selection: the largest D that meets on dev: FAR onsets fall by >= 50%; CARLA loses no warned episode; CARLA median delay <= 0.2 s;
D >= 56 m (the 60 km/h requirement). If one exists, run test once with that D and report it unchanged. If none, negative again and
test stays closed.

## Addendum result on dev, D committed before test (2026-11-01)
Selected D = 56 m (class-normalised cut 34.2): FAR 27/49 = 55%, false onsets 23.0 to 14.0 per 10 min, UNCLEAR suppressed 0, CARLA lost 0,
worst family median delay 0.0 s. D = 77 m cuts only 39%. Test runs once with `--class-norm --locked-c 34.2`, reported unchanged.

## Test result, single run (2026-11-01), D = 56 m unchanged
A73: FAR 10/18 = 56%, false onsets 7.33 to 4.00 per 10 min, UNCLEAR suppressed 0/10, delayed 0. CARLA test_highway, test_fa: lost 0, delay 0.0 s.
`test_ped` had no warning before the gate, so it says nothing. Still above the 1 per 10 min target. The gate needs no retraining.
Exploratory: the rule came after seeing FAR counts on both splits, and A73 labels have one labeller. Proposal only, runtime unchanged.

## Addendum 2026-11-02: limits of the CARLA check
Written after the test run. It changes no number above.

- **The CARLA check does not stress the gate.** First warnings have class-normalised height >= 38.6 px on dev and >= 48.2 px on test, all above the
  34.2 px cut (`fcw_gate_*_v2_range.json`, `h_first_warning`). So "lost 0, delay 0" only says that these episodes warned inside 56 m. It says nothing
  about a closing speed where TTC 3.5 s falls beyond 56 m. A fixed 56 m gate is unproven above about 57 km/h closing speed; a runtime version must use
  `h_min(v)` with a real speed input, and new data.
- **Dev and test ran different lead rules.** `dev_highway` and `dev_ped` logs carry `lead_source: lane`, while `test_highway`, `test_fa` and `test_ped` carry
  `lane+corridor-strict` (amendment before the test capture). The gate was selected on dev under a rule the test logs do not use.
- **`test_ped` 0/16 is explained.** Pedestrians are detected in those clips, 9 to 24 boxes in the 6 clips read, but `lead_track_id` is null on every frame, so
  no warning can fire. Strict lead needs the ego lane bin, overlap >= 0.5 and centre offset <= 1 m, which a crossing pedestrian does not meet. `dev_ped`
  under `lane` warned 16/16. So under the selected rule the FCW gives no pedestrian warning in this scenario, with or without any gate.
- This bears on R5: a 5-class model loses nothing in `test_ped` warnings, only because there were none. That is not evidence that pedestrians are safe to drop.
- The earlier gate study (vault `2026-10-16-fcw-gates-negative`, other clips) floored at 2.7 per 10 min. Together: a range gate helps and is not enough.
  All 9 A73 clips are used, so no further gate is selected in this project without new driving data.
