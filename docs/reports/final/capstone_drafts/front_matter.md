# Abstract

We evaluated a forward collision warning (FCW) system that runs on a Samsung Galaxy A73 with one forward-facing camera and no radar. The project owner labelled warnings from one daytime drive in Ho Chi Minh City, and 11 segments totalling 2.98 hours were used for evaluation. A warning was counted when the system went from no warning to a warning (an onset), and it was labelled invalid if the selected vehicle was outside the driver's actual or intended path.

In a separate development sample, most invalid warnings involved vehicles in other lanes that the system placed inside the estimated driving lane. Of 43 candidate fixes, only an offline filter that uses GPS and a map of divided roads (S12) passed its selection rule. It suppressed 6 of 78 invalid onsets and none of 87 baseline onsets labelled as involving a developing threat, lowering the false-warning rate from 26.2 to 24.2 per hour; the benchmark we set after the results, 17.2 per hour, was not met. The selection checked only the filter's speed margin on held-out segments, the filter was chosen among 14 candidates scored on reused segments, and it failed its on-phone test, so it remains a hypothesis for a new drive.

Among ten configurations compared on the same drive, the PC replay of the shipped app had the highest count of warnings labelled as involving a developing threat (97) and the second-highest false-warning rate (26.9 per hour). In the phone-log replay, changing only the lead selector lowered the observed false-warning rate to 17.5 per hour; the scorer counted 57 valid-threat onsets after the change against 97 before it, and no paired interval was reported for that onset-count contrast. In simulation, the audible warning met the published US timing benchmarks in none of the seven trials in each of three scenarios, and in the oracle ladder the warning rule accounted for the largest part of the lead-time gap. In cool-start replay the phone met the 10 frames-per-second target but not the 15.

The road evaluation covers one driver and one city, threat labels depended on the labeller (kappa 0.070), and the real-road miss rate could not be estimated. The prototype was not validated for safety.

**Keywords:** forward collision warning, monocular range, time to collision, on-device inference, false warnings, self-registered protocol.

# Contributions and evidence

Table 0.1. Which question does each contribution answer, and where is the evidence?

| Question | Contribution | Main result | Section |
|---|---|---|---|
| RQ1 false warnings | C2 root cause, C3 the map gate | origin: oncoming or adjacent vehicles in the lane polygon; S12 passed its gate (score +6, 0 of 87 lost); post-hoc -2.02 per hour [-3.84, -0.42], best of the 14 of 43 candidate rows scored on the reused test segments; targets A1 and K1 not met| 4.3; 4.2 for K1 |
| RQ2 limits | C5 a decomposition of warning-time loss | audible level passes 0 of 7 trials per NHTSA-style scenario (expected from the 1.5 s threshold); the rule loses 1.4 s, perception 0.6 s (1.0 s for two-wheelers) | 4.4 |
| RQ3 comparison | C4 a same-protocol comparison and a lead-rule ablation | OURS 97 valid-threat onsets, 26.9 false per hour; changing the lead rule on the phone path lowers false warnings by 9.4 per hour [3.0, 17.4]; on six segments replayed on the same phone the naive baseline had a lower observed invalid-onset rate under pessimistic counting (14.7 versus 30.0 per hour) but more nuisance onsets, and the optimistic paired interval was not reported | 4.5 |
| RQ4 feasibility | C1 an end-to-end pipeline with a measured deployment | F13 processed 12.17 frames/s in minutes 5 to 20 of the registered cool-start replay (T10 met) and 14.44 in minutes 0 to 5 (T15 missed); two separate hot runs averaged 9.80 and 5.17 frames/s over the whole run | 5.2 |
