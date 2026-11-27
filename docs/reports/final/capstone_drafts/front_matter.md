# Abstract

A forward collision warning (FCW) on one phone camera needs no radar, but it is judged by its false warnings as much as by its hits. We study a single-camera pipeline on a Samsung Galaxy A73 and ask which signals reduce false warnings (RQ1), where the warning rule loses time (RQ2), how the pipeline compares with open-source systems under one protocol (RQ3) and whether it runs in real time (RQ4). An onset is the moment a warning level rises from 0.

Candidate changes were recorded in a self-maintained protocol and scored on owner labels from one drive (11 test segments, 2.98 h) with leave-one-segment-out (LOSO) selection and paired bootstrap intervals. In a labelled development sample, most invalid warnings were vehicles of other lanes inside the ego-lane polygon. Of 43 candidate rows, only an offline map gate (S12) passed its LOSO gate, which cross-validated the margin only: it removed 6 of 78 invalid onsets and lost none of 87 valid-threat onsets (26.2 to 24.2 false warnings per hour). Its on-device test failed, it is the best of 14 rows scored on reused segments without multiplicity correction, and it remains a hypothesis for a new drive. The false-warning target (17.2 per hour, revised from 1 after the results) is not met. The shipped pipeline (OURS, its PC mirror) has the most valid-threat onsets among the compared systems (97) but the second-highest false-warning rate (26.9 per hour); changing only the lead-selection rule lowers both (26.9 to 17.5 false warnings per hour, 97 to 53 on the reported caught-threat count). In the CARLA timing audit the audible level met the NHTSA benchmark in none of the seven trials per scenario; its nominal 1.5 s trigger is later than all three benchmarks, and the oracle ladder found additional delay from perception (not an NCAP compliance test). The pipeline meets the registered cool-start 10 Hz target but not the 15 Hz target.

The data are one driver, one city and 4.3 hours; the threat flag depends on the labeller (kappa 0.070) and no miss rate is known. The app is a research prototype and we make no safety claim.

**Keywords:** forward collision warning, monocular range, time to collision, on-device inference, false warnings, self-registered protocol.

# Contributions and evidence

Table 0.1. Which question does each contribution answer, and where is the evidence?

| Question | Contribution | Main result | Section |
|---|---|---|---|
| RQ1 false warnings | C2 root cause, C3 the map gate | origin: oncoming or adjacent vehicles in the lane polygon; S12 passed its gate (score +6, 0 of 87 lost); post-hoc -2.02 per hour [-3.84, -0.42], best of the 14 of 43 candidate rows scored on the reused test segments; targets A1 and K1 not met| 4.3, 4.5 |
| RQ2 limits | C5 a decomposition of warning-time loss | audible level passes 0 of 7 trials per NHTSA-style scenario (expected from the 1.5 s threshold); the rule loses 1.4 s, perception 0.6 s (1.0 s for two-wheelers) | 4.4 |
| RQ3 comparison | C4 a same-protocol comparison and a lead-rule ablation | OURS 97 valid-threat onsets, 26.9 false per hour; changing the lead rule on the phone path lowers false warnings by 9.4 per hour [3.0, 17.4]; on the same phone a naive baseline has fewer false warnings (14.7 against 30.0 per hour) | 4.5 |
| RQ4 feasibility | C1 an end-to-end pipeline with a measured deployment | F13 processed 12.17 frames/s in minutes 5 to 20 of the registered cool-start replay (T10 met) and 14.44 in minutes 0 to 5 (T15 missed); two separate hot runs averaged 9.80 and 5.17 frames/s over the whole run | 5.2 |
