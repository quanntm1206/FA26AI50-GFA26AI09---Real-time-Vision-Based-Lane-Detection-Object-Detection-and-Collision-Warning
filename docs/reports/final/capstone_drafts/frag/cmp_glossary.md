# cmp glossary (ch4c_comparison_a75.md)

| Term | Definition | First file |
|---|---|---|
| amendment 75 | Registered protocol amendment that defines the comparison of OURS with open-source ADAS projects | ch4c_comparison_a75.md |
| addenda 75a to 75f | Later registrations under amendment 75: onset-counting fix (75a), labelling by a random prefix of clusters (75b), Lyne-ADAS on the phone (75c), nuisance flag and strict PPV (75d), owner review of the second labeller (75e), import of the review and agreement (75f) | ch4c_comparison_a75.md |
| tier A (native) | A system run with its own models and its own warning rule at repository defaults | ch4c_comparison_a75.md |
| tier B (same rule) | A system's detections or range fed into our warning rule (corridor 1.75 m, on40, ekf_h, levels 2.7 s and 1.5 s) | ch4c_comparison_a75.md |
| OURS, OURS_PC | The shipped pipeline; OURS_PC is its PC replay in the tier B path | ch4c_comparison_a75.md |
| OP, FP | openpilot v0.11.2 and flowpilot f2 supercombo model; lead x and speed fed into our rule (tier B) | ch4c_comparison_a75.md |
| VCA, LYNE, SDI, OADAS | Vehicle-CV-ADAS, Lyne-ADAS, self-driving-ish, open-adas; suffix _A = tier A run | ch4c_comparison_a75.md |
| LYNE_PHONE | The Lyne-ADAS L1 pipeline run on the Galaxy A73 (addendum 75c) | ch4c_comparison_a75.md |
| NAIVE | Simple mono forward collision warning baseline in the same APK (raw box-scale TTC, no EKF) from amendment 74 | ch4c_comparison_a75.md |
| onset | Rising edge of the lead warning level (level 0 to level >= 1; level 2 counted separately) | ch4c_comparison_a75.md |
| level 1, level 2 | Caution and imminent warning levels (OURS thresholds 2.7 s and 1.5 s TTC) | ch4c_comparison_a75.md |
| radar-true onset | Onset with radar TTC <= 4.0 s within [t - 0.5, t + 1.5] s (comma2k19 radar label) | ch4c_comparison_a75.md |
| false per hour | Radar-false (or owner-invalid) onsets divided by exposure hours, exact Poisson 95 % interval | ch4c_comparison_a75.md |
| PPV, strict PPV | Valid threat divided by valid threat plus invalid; strict PPV also counts neutral labelled onsets in the denominator (75d) | ch4c_comparison_a75.md |
| nuisance per hour | Onsets flagged by the owner as unnecessary (valid, no threat, lead far or not closing) per hour (75d) | ch4c_comparison_a75.md |
| pessimistic / optimistic / estimate | Unlabelled onsets counted invalid / counted neutral / ratio estimate from the labelled sample (75b) | ch4c_comparison_a75.md |
| IVBSS owner labels | Labels by the IVBSS definition (valid, invalid, unsure; threat developed y/n), made blind by the owner (amendment 37 definition) | ch4c_comparison_a75.md |
| claims rule | "X better than Y" only if the paired bootstrap 95 % interval (10,000 resamples, seed 75) excludes 0 | ch4c_comparison_a75.md |
| D-d, v2m, ekf_h, on40, geo_hold, S12 | Components of the shipped pipeline (detector, range, TTC filter, range and closing gate, lead selection, onset gate) | ch4c_comparison_a75.md |
| comma2k19 | Public driving dataset with radar; Chunk_1, 188 one-minute segments used as a radar-label side benchmark | ch4c_comparison_a75.md |
