# Abstract

A forward collision warning (FCW) that runs on one phone camera is attractive because it needs no radar, but it is judged by its false warnings as much as by its hits. This report studies a complete single-camera pipeline on a Samsung Galaxy A73: a detector on the phone GPU, a lane model on its neural processor, range, time to collision (TTC), lead selection and a two-level warning. We ask four questions: which signals reduce false warnings without losing real threats (RQ1), where the warning rule loses time (RQ2), how it compares with open-source systems under one protocol (RQ3), and whether it runs in real time on a mid-range phone (RQ4).

We treated warning quality as a self-registered programme of 79 amendments, scored with a human definition of a valid warning from a field operational test, leave-one-segment-out selection, paired bootstrap intervals and tests on the device. The pipeline reaches the 10 Hz target on a cool phone and misses it on a hot one. Most false warnings are oncoming or adjacent vehicles swallowed by the ego-lane polygon. Of the registered experiments only an offline map gate passed: it cut false level-1 warnings from 26.2 to 24.2 per hour on 11 test segments (-2.02, 95 % interval -3.84 to -0.42) without losing any of 87 valid threats. Every filter built on the image failed its gate. In a comparison with six open-source projects the pipeline catches the most valid threats (97) but warns falsely more than six of nine other systems (26.9 per hour against 1.1 for openpilot and 4.1 for flowpilot); a one-factor ablation shows that the lead-selection rule is a measured lever (9.4 false warnings per hour on the phone path).

The data are one driver, one city and about 4.3 hours, and two labellers agree on whether a warning is valid (kappa 0.990) but not on whether a threat developed (kappa 0.070). We therefore report a trade-off and its limits, and no claim of safety.

**Keywords:** forward collision warning, monocular range, time to collision, on-device inference, false warnings, self-registered protocol.

# Contributions and evidence

Table 0.1. Which question does each contribution answer, and where is the evidence?

| Question | Contribution | Main result | Section |
|---|---|---|---|
| RQ4 feasibility | C1 an end-to-end pipeline with a measured deployment | T10 met in the registered cool-start replay (12.17 Hz, minutes 5-20; G1 runs 12.64 and 12.20 Hz); separate hot runs 9.80 and 5.17 Hz | 5.2 |
| RQ2 limits | C2 a self-registered record of 79 amendments | audible level passes 0 of 7 trials per NHTSA-style scenario; the rule loses 1.4 s, perception 0.6 s | 4.4 |
| RQ3 false warnings | C2 root cause, C3 the map gate | origin: oncoming or adjacent vehicles in the lane polygon; S12 -2.02 per hour [-3.84, -0.42], 0 of 87 lost | 4.3 |
| RQ4 comparison | C4 a fair comparison and a lead-rule ablation | OURS 97 valid threats caught, 26.9 false per hour; lead rule effect 9.4 per hour [3.0, 17.4] | 4.5 |
