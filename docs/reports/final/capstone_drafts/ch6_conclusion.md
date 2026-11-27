# Chapter 6. Conclusion and future work

**What this chapter answers.** What the evidence says about each research question, how far it can be trusted, and what should be done next. Numbers are those of the sections named; none is new.

## 6.1 Answers to the research questions

Table 6.1. What did each research question find, how strong is the evidence, and where is it?

| Question | Finding | Evidence level | Where |
|---|---|---|---|
| RQ1 false warnings | Most invalid onsets are oncoming or adjacent vehicles swallowed by the ego-lane polygon. Of the registered candidates, only the map gate S12 passed a zero-loss gate on the A73 test segments (score +6, 0 of 87 valid threats lost); a post-hoc bootstrap gives -2.02 per hour [-3.84, -0.42] (26.2 to 24.2), as the best of the 14 rows of Table C.4.13 (of 43) scored on the reused test segments. Every image-only filter scored on the A73 data failed its gate. The registered targets (at most 1 false warning per hour, 1.0 per minute on KITTI) are not met (24.2 per hour; 1.637 per minute). On the same phone, a naive box-scale TTC baseline gave fewer false warnings than the shipped stack (14.7 against 30.0 per hour on six segments, paired difference 15.3, CI 4.06 to 29.46) with a similar number of valid-threat onsets (63 against 69), but more nuisance onsets | Weak to moderate: one drive day, selection on reused segments, ABBA run failed | Sections 4.3 and 4.5 |
| RQ2 limits | The warning rule limits timing more than perception: the audible level passed 0 of 7 trials in each NHTSA-style scenario, and the largest median loss of warning time is the threshold design (1.4 s) before perception (0.6 s) | Moderate: simulator and one drive, pre-registered gates | Section 4.4 |
| RQ3 comparison | OURS has the most valid-threat onsets (97; one threat can give several onsets) but more false level-1 warnings per hour (26.9) than OP (1.1), FP (4.1) and four other rows; against OURS_PC there is no measurable difference (0.0 to 16.1, a bound at zero). Changing the lead rule, the one factor varied, lowers false warnings on the phone path by 9.4 per hour; detector, tracker and range could not be separated | Moderate to weak: threat labels depend on the labeller (kappa 0.070); OURS onsets were labelled mostly in earlier, non-blind sessions | Section 4.5 |
| RQ4 feasibility | The pipeline reaches the 10 Hz target on a cool phone (12.64 and 12.20 Hz in two runs) but not on a hot one (9.80 and 5.17 Hz in thermal state MODERATE, where the real warning at 560 s was lost); with a fan both arms ran at about 13.5 Hz | Moderate: few runs, one phone, fan test not a controlled thermal test | Section 5.2 |

## 6.2 What the work shows

The main lesson is about where the errors come from. The perception models meet their accuracy gates on public benchmarks (their parity, line-type, lane-change and fidelity gates failed, Table 4.2.5), yet the shipped pipeline warns falsely about 27 times per hour of driving on the test segments, and the choice of the lead vehicle is a measured lever (Section 4.5), while whether detection also contributes could not be separated (on KITTI the phone detector path adds false warnings, Section 5.3): a vehicle in the opposite carriageway enters the ego-lane polygon, and a predicted TTC makes it a threat. The one experiment that passed its gate was conditioned on a map of divided roads rather than on image features alone, and it removes only a few invalid onsets because most invalid onsets lie on undivided city roads. The oracle and ablation results point the same way for the parts they cover: the warning rule and lead selection are levers; the ablation could not separate detector, tracker and range, so it does not show that a better detector would not help.

The warning chain itself is not shown to help on this drive; the naive baseline also had more nuisance onsets (17.8 against 1.4 per hour) and a lower strict precision (0.48 against 0.56), and the three components it lacks were removed together, so none is isolated. On six phone segments the naive box-scale TTC baseline, which lacks ekf_h, on40 and S12 but shares detector, lane model and lead selection, gave 14.7 false warnings per hour against 30.0 (pessimistic) for the full stack, with 63 against 69 valid-threat onsets (Section 4.5). Filters that lower TTC error on KITTI did not lower false warnings on the A73 drive.

The comparison adds a trade-off, not a ranking. Systems whose warnings are rare (OP, FP) have few false warnings and few valid-threat onsets; OURS warns more and has more valid-threat onsets. Which point on that curve is acceptable depends on the user, and our labels cannot settle it alone, because the metrics that use the threat flag change with the person who sets it.

## 6.3 Threats to validity

- *Data.* One driver, one phone and mount, one city, daytime, 2.98 hours of test and 1.33 hours of development. Intervals are wide and several verdicts sit near zero (Table 6.1, RQ3).
- *Selection.* The leave-one-segment-out test of S12 uses data seen during development, and S12 became the app default although its on-device run failed; both facts are disclosed. A new drive is needed before any claim of generalisation.
- *Labels.* The owner is the final decider and a second person labelled half of the warnings; the owner's review concurs on valid versus invalid (kappa 0.990; not independent agreement, since the owner saw the labels), on whether a threat developed it does not (kappa 0.070: the owner marked 71 of 484 clusters as threat developed, the second labeller 3), so every valid-threat figure uses the owner's definition.
- *Misses and ground truth.* Labels exist only for onsets that some system raised, so "0 of 87 valid threats lost" is relative to the warnings of S0 and no miss rate is known; there is no range or TTC truth on the target roads, so every A73 number is an agreement and not an accuracy.
- *Timeliness and simulation.* The audible level passes 0 of 7 NHTSA-style trials in each scenario; the 40 m gate caps the warning time at highway speed; the closed loop passes its false-warning gate only with the post-hoc rule R30 and uses the 3.5 s rule of the PC pipeline, not the rule of the app; two-wheelers have a range bias of +73 % below 10 m and their brake lights were not checked.
- *Frame rate.* Every frame-rate number is a replay of one 20-minute clip on one phone; the hot-phone result is two runs, and the lost warning at 560 s is a marginal event (minimum TTC 2.77 s against 2.7 s).
- *Comparison.* Ports of the other systems are re-implementations; home advantages (Lyne on Indian roads, VCA on COCO, OP and FP on comma-fleet data) are disclosed, not corrected. The ablation cannot separate detector, tracker and range from each other.
- *Ethics and data.* The driver is an author who agreed to the recording; other road users could not consent and were blurred with a tool whose recall is not measured; raw video is not published; no ethics review was sought and the raw videos are kept in a private group Drive until grading (Section 3.6).
- *Reproducibility.* The phone runs record model hashes but not an app commit. Seeds of the training runs are given where the sources record them (Appendix E).

## 6.4 Future work

1. A new drive day, ideally with another driver and phone, scored once under the rules registered here, to test S12 and the lead-selection results out of sample.
2. A lane or lead model trained with explicit opposite-carriageway labels, evaluated by the same onset protocol; the CARLA runs show that the lane model is a lever, and our fine-tunes failed their gates (Section 4.3).
3. Logging of raw detections on the phone, which would allow the detector and tracker factors of the ablation to be separated.
4. A second labeller on the threat flag with a written guideline, so that metrics that depend on it can be claimed.
5. Maps of divided roads beyond one city, and a check of how often the S12 gate would fire elsewhere.

> **Findings.**
> - The phone pipeline runs in real time when cool and fails the frame-rate gate when hot; changing the lead rule alone measurably changes false warnings, while the role of the detector could not be isolated.
> - Only a map-conditioned gate reduced false warnings without losing real ones in leave-one-segment-out, and it is a hypothesis for a new drive; the comparison shows a valid-threat-onset-versus-false-warning trade-off, not a winner.
> - All claims are bounded by one driver, one city and about 4.3 hours; the next step is an out-of-sample drive.
