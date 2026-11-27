# Abstract

A forward collision warning (FCW) on one phone camera needs no radar, but it is judged by its false warnings as much as by its hits. We study a single-camera pipeline on a Samsung Galaxy A73 (GPU detector, neural-processor lane model, range, time to collision (TTC), lead selection, two warning levels) and ask which signals reduce false warnings (RQ1), where the warning rule loses time (RQ2), how the pipeline compares with open-source systems under one protocol (RQ3) and whether it runs in real time (RQ4). An onset is the moment a warning level rises from 0; level 1 is visual (TTC of at most 2.7 s) and level 2 audible (TTC of at most 1.5 s).

Candidate changes were recorded in a self-maintained protocol (76 numbered amendments) and scored on owner labels from one drive: 11 test segments (2.98 h), leave-one-segment-out (LOSO) selection and paired bootstrap intervals. Among 107 onsets labelled on three development segments, 62 were invalid, most of them vehicles of other lanes inside the ego-lane polygon. Of 43 candidate rows, only an offline map gate (S12) passed its LOSO gate (6 of 78 invalid onsets removed, none of 87 valid-threat onsets lost; 26.2 to 24.2 false warnings per hour). It is the best of 14 rows scored on reused segments, uncorrected for multiple comparisons, and its on-device test failed, so it is a hypothesis for a new drive although it became the default by author override. The false-warning target A1 (17.2 per hour, revised after the results from 1 per hour) is not met. The PC mirror of the shipped pipeline (OURS) has the highest count of valid-threat onsets among the compared systems (97) but the second-highest false-warning rate (26.9 per hour), and on the same phone a naive baseline had fewer invalid-labelled onsets. Changing only the lead-selection rule lowers false warnings (26.9 to 17.5 per hour) and valid-threat onsets (97 to 53). In CARLA the audible level missed the NHTSA lines in 0 of 7 trials per scenario, as its 1.5 s threshold implies, with a median loss of 1.4 s to the threshold and 0.6 s to perception. The shipped variant meets the registered cool-start 10 Hz target but not the 15 Hz target, and hot runs averaged below 10 Hz.

The data are one driver, one city and 4.3 hours; the threat flag depends on the labeller (kappa 0.070), and most OURS onsets were labelled while the labeller could see the system. Valid-threat onsets are warnings, not threats, and no miss rate is known. The app is a research prototype and we make no safety claim.

**Keywords:** forward collision warning, monocular range, time to collision, on-device inference, false warnings, self-registered protocol.

# Contributions and evidence

Table 0.1. Which question does each contribution answer, and where is the evidence?

| Question | Contribution | Main result | Section |
|---|---|---|---|
| RQ1 false warnings | C2 root cause, C3 the map gate | origin: oncoming or adjacent vehicles in the lane polygon; S12 passed its gate (score +6, 0 of 87 lost); post-hoc -2.02 per hour [-3.84, -0.42], best of the 14 of 43 candidate rows scored on the reused test segments; targets A1 and K1 not met| 4.3, 4.5 |
| RQ2 limits | C5 a decomposition of warning-time loss | audible level passes 0 of 7 trials per NHTSA-style scenario (expected from the 1.5 s threshold); the rule loses 1.4 s, perception 0.6 s (1.0 s for two-wheelers) | 4.4 |
| RQ3 comparison | C4 a same-protocol comparison and a lead-rule ablation | OURS 97 valid-threat onsets, 26.9 false per hour; changing the lead rule on the phone path lowers false warnings by 9.4 per hour [3.0, 17.4]; on the same phone a naive baseline has fewer false warnings (14.7 against 30.0 per hour) | 4.5 |
| RQ4 feasibility | C1 an end-to-end pipeline with a measured deployment | 10 Hz on a cool phone (12.64 and 12.20 Hz), not on a hot one (9.80 and 5.17 Hz) | 5.2 |
