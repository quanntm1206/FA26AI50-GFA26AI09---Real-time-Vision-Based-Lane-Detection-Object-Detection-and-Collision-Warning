# Chapter 6. Conclusion and future work

**What this chapter answers.** What the evidence says about each research question, how far it can be trusted, and what should be done next. Numbers are those of the sections named; none is new.

## 6.1 Answers to the research questions

Table 6.1. What did each research question find, how strong is the evidence, and where is it?

| Question | Finding | Evidence level | Where |
|---|---|---|---|
| RQ4 feasibility | The pipeline meets the 10 Hz target in the registered cool-start replay (12.17 Hz, minutes 5-20; 12.64 and 12.20 Hz in two G1 runs) but not on a hot one (9.80 and 5.17 Hz in thermal state MODERATE, where the real warning at 560 s was lost); with a fan both arms ran at about 13.5 Hz | Moderate: few runs, one phone, fan test not a controlled thermal test | Section 5.2 |
| RQ2 limits | The warning rule limits timing more than perception: the audible level passed 0 of 7 trials in each NHTSA-style scenario, and the largest median loss of warning time is the threshold design (1.4 s) before perception (0.6 s) | Moderate: simulator and one drive, pre-registered gates | Section 4.4 |
| RQ1 false warnings | Most invalid onsets are oncoming or adjacent vehicles swallowed by the ego-lane polygon. Of the registered experiments, only the map gate S12 passed: false level-1 warnings fell from 26.2 to 24.2 per hour (-2.02, 95 % interval -3.84 to -0.42) with 0 of 87 valid threats lost; every filter built on the image failed its gate | Weak to moderate: one drive day, selection on seen data, ABBA run failed | Section 4.3 |
| RQ4 comparison | OURS catches the most valid threats (97) but has more false level-1 warnings per hour (26.9) than OP (1.1), FP (4.1) and four other rows; against OURS_PC there is no measurable difference (0.0 to 16.1). The lead-selection rule is the factor with a measurable effect (-9.4 per hour when changed on the phone runs) | Moderate to weak: threat labels depend on the labeller (kappa 0.070) | Section 4.5 |

## 6.2 What the work shows

The main lesson is about where the errors come from. The perception models meet their own gates on public benchmarks, yet the shipped pipeline warns falsely about 27 times per hour of driving on the test segments, because the choice of the lead vehicle, not the detection of vehicles, is what fails: a vehicle in the opposite carriageway enters the ego-lane polygon, and a predicted TTC makes it a threat. The one experiment that helped used information that does not come from the image (a map of divided roads). The oracle and ablation results point the same way: the warning rule and lead selection are the levers; a better detector is not.

The comparison adds a trade-off, not a ranking. Systems whose warnings are rare (OP, FP) have few false warnings and few valid threats caught; OURS warns more and catches more. Which point on that curve is acceptable depends on the user, and our labels cannot settle it alone, because the metrics that use the threat flag change with the person who sets it.

## 6.3 Threats to validity

- *Data.* One driver, one phone and mount, one city, daytime, 2.98 hours of test and 1.33 hours of development. Intervals are wide and several verdicts sit near zero (Table 6.1, RQ4).
- *Selection.* The leave-one-segment-out test of S12 uses data seen during development, and S12 became the app default although its on-device run failed; both facts are disclosed. A new drive is needed before any claim of generalisation.
- *Labels.* The owner is the final decider and a second person labelled half of the warnings; agreement on valid versus invalid is high (kappa 0.990), on whether a threat developed it is not (kappa 0.070).
- *Comparison.* Ports of the other systems are re-implementations; home advantages (Lyne on Indian roads, VCA on COCO, OP and FP on comma2k19) are disclosed, not corrected. The ablation cannot separate detector, tracker and range from each other.
- *Reproducibility.* The phone runs record model hashes but not an app commit. Seeds of the training runs are given where the sources record them (Appendix E).

## 6.4 Future work

1. A new drive day, ideally with another driver and phone, scored once under the rules registered here, to test S12 and the lead-selection results out of sample.
2. A lane or lead model trained with explicit opposite-carriageway labels, evaluated by the same onset protocol; the CARLA runs show that the lane model is a lever, and our fine-tunes failed their gates (Section 4.3).
3. Logging of raw detections on the phone, which would allow the detector and tracker factors of the ablation to be separated.
4. A second labeller on the threat flag with a written guideline, so that metrics that depend on it can be claimed.
5. Maps of divided roads beyond one city, and a check of how often the S12 gate would fire elsewhere.

> **Findings.**
> - The phone pipeline runs in real time when cool and fails the frame-rate gate when hot; the main error is the choice of lead, not detection.
> - Only a signal from outside the image (the map gate) reduced false warnings without losing real ones; the comparison shows a recall-versus-false-warning trade-off, not a winner.
> - All claims are bounded by one driver, one city and about 4.3 hours; the next step is an out-of-sample drive.
