# Abstract

A forward collision warning (FCW) on one phone camera needs no radar, but it is judged by its false warnings as much as by its hits. We study a single-camera pipeline on a Samsung Galaxy A73 (GPU detector, neural-processor lane model, range, time to collision (TTC), lead selection, two warning levels) and ask which signals reduce false warnings (RQ1), where the warning rule loses time (RQ2), how the pipeline compares with open-source systems under one protocol (RQ3) and whether it runs in real time (RQ4). An onset is the moment a warning level rises from 0; level 1 is visual (TTC of at most 2.7 s) and level 2 audible (TTC of at most 1.5 s).

Warning quality was studied as self-registered protocol amendments numbered 1 to 76, scored with the valid-warning definition of a field operational test, leave-one-segment-out selection and paired bootstrap intervals on 11 test segments (2.98 h). Among 107 labelled development onsets, 62 were invalid, and most of these were vehicles of other lanes inside the ego-lane polygon. Of 43 candidate fixes, only an offline map gate (S12) passed a zero-loss gate on the test segments (6 of 78 invalid onsets removed, none of 87 valid threats lost; 26.2 to 24.2 false warnings per hour). As the best of 14 rows scored on reused segments, uncorrected for multiple comparisons, it is a hypothesis for a new drive. The targets are not met, including A1 revised to the median of similar systems (17.2 false warnings per hour). The shipped pipeline (OURS) has the highest count of valid-threat onsets among the compared systems (97; not measurably above LYNE, SDI, VCA_A or, on six segments, PHONE_NAIVE) but more false warnings per hour (26.9 under the comparison's counting) than six of nine other systems, and a naive baseline on the same phone had fewer onsets labelled invalid. Changing only the lead-selection rule lowers false warnings (26.9 to 17.5 per hour) and valid-threat onsets (97 to 53). In CARLA, against the 2.4 s NHTSA line, the audible level loses a median 1.4 s to its threshold and 0.6 s to perception (medians of 31 collisions). The pipeline reaches 10 Hz on a cool phone and misses it on a hot one.

The data are one driver, one city and 4.3 hours; the threat flag depends on the labeller (kappa 0.070), and most onsets of the shipped system were labelled while the labeller could see which system produced the warning. Valid-threat onsets are warnings, not threats, and no miss rate is known. The app is a research prototype and we make no safety claim.

**Keywords:** forward collision warning, monocular range, time to collision, on-device inference, false warnings, self-registered protocol.

# Contributions and evidence

Table 0.1. Which question does each contribution answer, and where is the evidence?

| Question | Contribution | Main result | Section |
|---|---|---|---|
| RQ1 false warnings | C2 root cause, C3 the map gate | origin: oncoming or adjacent vehicles in the lane polygon; S12 passed its gate (score +6, 0 of 87 lost); post-hoc -2.02 per hour [-3.84, -0.42], best of the 14 of 43 candidate rows scored on the reused test segments; targets A1 and K1 not met| 4.3, 4.5 |
| RQ2 limits | C5 a decomposition of warning-time loss | audible level passes 0 of 7 trials per NHTSA-style scenario (expected from the 1.5 s threshold); the rule loses 1.4 s, perception 0.6 s (1.0 s for two-wheelers) | 4.4 |
| RQ3 comparison | C4 a same-protocol comparison and a lead-rule ablation | OURS 97 valid-threat onsets, 26.9 false per hour; changing the lead rule on the phone path lowers false warnings by 9.4 per hour [3.0, 17.4]; on the same phone a naive baseline has fewer false warnings (14.7 against 30.0 per hour) | 4.5 |
| RQ4 feasibility | C1 an end-to-end pipeline with a measured deployment | 10 Hz on a cool phone (12.64 and 12.20 Hz), not on a hot one (9.80 and 5.17 Hz) | 5.2 |
