# Defence Q&A prep (AI part, FA26AI50)

Rule for every answer: concede the fact first, then say what it does and does not show, then say what you would do next. Never use "pre-registered", "recall" or "safe". Numbers are those of the thesis; nothing here is new evidence.

## About the false-warning target (A1)
A1 was first set at 1 per hour by the group and was revised after the A73 results to 17.2 per hour, the median of the nine other rows of Table 4.5.2. The report says so once (Section 3.1). Say it the same way in the defence: the first target was too strict against similar systems, the revised one is still not met (24.2 to 26.9 per hour). Be ready for "why that value?": it is the peer median under the same protocol, the peers were run by the group, and the lowest rows (OP 1.1, FP 4.1) warn rarely (16 and 25 valid-threat onsets). For scale, IVBSS reports about 0.07 false alerts per hour on different hardware.

## The ten questions

**1. "You designed the rules, labelled the data and decided disputes, and the protocol is a self-kept file. Why believe the gate verdicts?"**
- Say: the file is version-controlled and records the order of entries, but it carries no independent time stamp and I do not call it pre-registered. Post-hoc steps (S12 default, latency-guard rewording, seven-class AP7, R30 and capture fix, addendum 75h) are marked where they occur. Negative results are kept (40 of 43 rows failed).
- Strength: transparency and the number of failures kept. Weakness: dates are not attested; amendments 59 to 76 were written in two days.
- Next: the next drive is scored once, with the rules hashed and given to the supervisor before the drive.

**2. "26.9 false warnings per hour against a target of 1. What is the system for?"**
- Say: the target is not met and the report says so. It is a research prototype with no safety claim. The measured cause is other-lane vehicles inside the ego-lane polygon, and changing the lead rule alone lowers the rate (26.9 to 17.5) at a cost of valid-threat onsets (97 to 57 scorer-labelled onsets). The metric is onsets because a driver experiences a warning as an event, not as seconds.
- Strength: the root cause and the one-factor ablation. Weakness: no driver-tolerance data, no user study; the IVBSS 0.07 per hour is a different system and is context only.

**3. "A naive box-scale TTC baseline has about half the false warnings. Why ship the full chain?"**
- Say: on six phone segments the naive baseline had fewer invalid-labelled onsets (14.7 against 30.0; difference 15.3, CI 4.06 to 29.46), but more nuisance onsets (17.8 against 1.4 per hour), lower strict precision (0.48 against 0.56) and no measurable difference in valid-threat onsets (63 against 69). The chain was chosen on KITTI TTC error, and the comparison came later. It is a finding: the benefit of the chain is not shown on this drive, and the three components it lacks (ekf_h, on40, S12) were removed together, so none is isolated.
- Weakness: six segments, pessimistic counting only for the interval. Next: remove one component at a time.

**4. "Why is S12 the default when its ABBA run failed and the evidence is weak?"**
- Say: it was an author decision, disclosed. Facts: leave-one-segment-out score +6, 0 of 87 valid threats lost, the ABBA event was marginal (minimum TTC 2.77 s against 2.7 s) and two A runs gave 4 and 11 false onsets, so the gate had low power. It is the best of the 14 rows scored on the same reused test segments, with no correction for that selection, and the gate is a leave-one-segment-out score above zero with no segment losing two or more valid threats, not a zero-loss rule; so I present it as a hypothesis for a new drive. Do not invent a rationale that the register does not hold; check amendment 59 before the defence.
- Weakness: this is the thesis's most exposed point.

**5. "What does '97 valid-threat onsets' mean? What is your recall?"**
- Say: it counts warnings labelled valid with a threat developed, by the owner's definition. It is not recall: labels exist only for onsets that some system raised, so no miss rate is known. The threat flag has kappa 0.070 because the owner marked 71 of 484 clusters and the second labeller 3, a definitional mismatch, so every valid-threat figure uses the owner's definition. OURS is not measurably above LYNE, SDI, VCA_A or (on six segments) PHONE_NAIVE.
- Next: a written guideline for the threat flag and a blind relabelling of a sample of OURS onsets.

**6. "Is the comparison fair?"**
- Say: no, and the report lists the advantages of OURS: its detector and lane student were fine-tuned on this drive, S12 was selected on the same 11 segments, most of its onsets were labelled non-blind. Other systems are re-implemented ports, and openpilot was engaged in the recordings. The non-blind labelling is a risk of bias in the valid-threat counts (direction and size not measured); OURS also has the second-highest false-onset rate, with eight of the nine other rows lower, so the false-warning result is not explained by a handicap. RQ3 is read as a trade-off, not a ranking.
- Weakness: the strict claim "better" is unavailable in both directions.

**7. "The audible threshold (1.5 s) fails the NHTSA lines (2.0 to 2.4 s) by design. Why choose it?"**
- Say: the 0 of 7 result follows from the threshold and the report says it was expected; I make no NCAP-compliance claim. The oracle ladder compares elapsed lead time before impact: the rule accounts for a median 1.4 s gap (oracle 1.0 s against a 2.4 s reference) and perception 0.6 s; this is not a measured shortfall against the NCAP TTC-at-onset criterion, and medians need not sum. At 20.1 m/s an accurate 40 m gate would allow onset no earlier than about 2.0 s before impact; the app gates on estimated range, and the audit does not separate gate delay from estimation delay.
- Verify before the defence: the exact reason the 1.5 s level was registered (check the protocol). If the register holds none, say it was a design choice and not derived from the standard.

**8. "A dashboard phone is hot. Is 'real time' a defensible answer?"**
- Say: T10 was met in the registered cool-start replay (12.17 processed frames/s in minutes 5 to 20, 14.44 in minutes 0 to 5; T15 missed). Separate hot runs (9.80 and 5.17 frames/s over the whole run) lie outside that registered test and lost the marginal real warning at 560 s. Frames per second are processed frames, not fresh TTC updates. With a fan both arms ran at about 13.5 Hz. All numbers are replays of one 20-minute clip on one phone, with no live-camera run. RQ4 is answered conditionally.
- Next: a live-camera run in a car with and without airflow.

**9. "How can KITTI frames per minute and A73 onsets per hour support one story? Why do KITTI TTC gains not reduce A73 false warnings?"**
- Say: they are never compared; units differ and the report says so. TTC accuracy (MAE 37.23 s to 0.60 s on KITTI replay) and false warnings are different axes: A73 false warnings come mainly from selecting the wrong lead (other-lane vehicles), not from TTC error. Even on KITTI the false-warning target is missed (1.637 against 1.0 per minute).
- Strength: the root-cause finding. Weakness: filters that lower TTC error did not help false warnings, so the KITTI work is of limited value for the target.

**10. "Poisson and Wilson intervals assume independent onsets. How much confidence is left in 'OURS more false'?"**
- Say: Poisson and Wilson intervals are descriptive and the report says so. Claims rest on the paired segment bootstrap (10,000 resamples), which is coarse with 6 or 11 segments. The strong claims are OURS against OP and FP (lower bounds about 12 to 16 per hour) and the ablation (9.4 per hour, CI 3.0 to 17.4); the weak ones (VCA 0.4, PHONE_NAIVE 1.2) are labelled borderline, and no multiplicity correction was applied.
- Next: new drive, segment-level bootstrap for every headline interval.

## Extra questions from the second external panel (rounds 1 to 6)

**11. "S12 'identifies the opposite carriageway'. Does it?"**
- Say: no. It matches the ego road on a map, labels it divided, and flags a fast-closing, laterally steady track as a possible opposite-carriageway vehicle from camera-derived speeds. It does not verify the selected vehicle's carriageway; a blocked onset is not necessarily invalid under the owner's path criterion. Another OSM candidate exists in the register, so S12 was only the one that passed the A73 offline gate.
- Next: a labelled sample of blocked onsets.

**12. "R30 passed the CARLA false-warning gate. Is that a result?"**
- Say: no. The frozen rule missed the registered limit (1.41 per 10 minutes against 1.0). R30 lowered the point estimate to 0.938 on the episodes used to choose it; its interval reaches 1.848. It is a post-hoc variant with no confirmatory verdict.

**13. "Did you need to label the 272 unlabelled clusters?"**
- Say: the map-gate variants failed under both counting treatments, but I do not claim labelling was unnecessary: further labels cannot reverse a hard-cap loss of an already labelled onset, yet they could change the credit for invalid onsets removed.

**14. "Do the ablation intervals apply to valid threats?"**
- Say: only to the reported caught-threat tally (53 for V1 against 97 for OURS; 40 to 58 for V2 against OURS_PC), whose counting rule is undocumented. They do not apply to scorer-labelled onsets or distinct threats.

**15. "Your UI shows SAFE. Is the scene safe?"**
- Say: no; SAFE means no active warning. The label should read NO ACTIVE WARNING; the thesis states this and the footer says the app is a research prototype.

**16. "Does a 12 Hz processed-frame rate mean 10 Hz TTC updates?"**
- Say: no. The thesis counts processed frames per second; between real detections, boxes are predicted and range and TTC copied, and the 0.2 s detector gap is a scheduler target, not a guarantee under throttling.

**17. "22 of 22 in CARLA: was that a clean one-shot test?"**
- Say: no. The first scored rear-end capture exposed a controller defect; after the fix the same 22 episodes were captured and scored again with the warning rule unchanged. It is a rerun, not an independent test, and it uses the PC 3.5 s rule.

**18. "Is TTC independent of the range estimator?"**
- Say: only the raw box-scale estimate for a fixed track. A different range estimate can change which track is selected, whether a TTC is emitted and whether the gates allow an onset, so the warning chain is not range-invariant.

**19. "Do 12 processed frames per second give 10 TTC updates per second?"**
- Say: no. T10 is a processed-frame target; intermediate frames reuse the last TTC and the fresh-update rate is not reported.

**20. "What do the label batches b3 and b4 cover?"**
- Say: b3 is the label batch for the Lyne phone run (reported size 37) and b4 the 26 new ablation clusters. The report does not map b3 entries to scored onsets; after matching, no LYNE_PHONE onset was unlabelled.

**21. "Which number goes into the A1 test, 26.9 or 24.2? And does the upper bound pass?"**
- Say: A1 is claimed only if the Poisson 95 % upper bound is at most 17.2 per hour (Table 3.1). For S12 the offline rate is 24.20 per hour with an interval of 18.93 to 30.47, so A1 is not met; 26.9 belongs to OURS, the PC mirror scored under addendum 75a, and is not the number of the A1 test.

**22. "Under which rules did the CARLA closed loop run? Are they the app's?"**
- Say: no. The loop uses the PC pipeline's own rule: warning at TTC below 3.5 s in two frames, no range gate, lead taken from the lane with a strict corridor, and in pass 2 the ego brakes at maximum 1.2 s after the first warning. 22 of 22 is a rerun after a controller fix, with a Clopper-Pearson lower bound of 0.846.

**23. "Is the lane parity improvement from 0.9033 to 0.953 a like-for-like step?"**
- Say: no. 0.9033 is the strict phone-versus-PC parity of the first fp16 GPU export (0.9433 under the tolerant rule, gate 0.95); 0.953 is the app run of the shipped QDQ u16 HTP export, a different export and runtime. Do not subtract them.

**24. "Write the S12 rule exactly."**
- Say: S12 blocks only a new onset, when GPS matches a divided road, ego speed is known, the lead has at least 3 samples in 1.0 s, the negated range slope exceeds ego speed plus 2 m/s and the absolute lateral slope is below 0.5 m/s. Missing GPS, unknown speed or an undivided road never blocks. It is a heuristic and does not verify the lead's carriageway.

**25. "Does changing the height prior change warnings if TTC does not use it?"**
- Say: the raw box-scale TTC for a fixed track does not use the prior, but range does, and range acts through the on40 gate, lead selection and S12; so the prior can change whether an onset is issued: a lower range can move the lead under the 40 m limit or the closing-speed ceiling of the on40 gate, change which lead is nearest, or push the implied closing speed under the 0.5 m/s floor so that no TTC is emitted.

**26. "A system that flickers 0, 1, 0, 1 on one real threat: how many valid-threat onsets?"**
- Say: it can score several onsets for one threat, which is why valid-threat onsets are not recall. Counting per event with one hit per system per threat needs event identities that the labels do not provide; the report states this and claims no miss rate.

**27. "0 of 7 per NCAP scenario, the 1.4 s rule gap and 22 of 22: do they contradict each other?"**
- Say: no, they measure different things. 0 of 7 uses the true TTC at audible onset against the NHTSA lines; 1.4 s is the gap in elapsed lead time before impact against a 2.4 s reference in the oracle ladder; 22 of 22 is the PC closed loop with its own 3.5 s rule, rerun after a controller fix. They must not be mixed or subtracted.

**28. "Prove that the drop from 26.9 to 17.5 per hour comes from the lane polygon being wrong."**
- Say: the study cannot. The lead-selector swap changes the polygon and the hold together, the 94 % audit covers the development subset only, and the time-based label matcher does not verify the vehicle. The scorer counts 97 and 57 valid-threat onsets, and no paired interval is reported for that contrast.

**29. "F13 runs at 12.17 FPS. Does that mean 10 fresh TTC updates per second, and what is the latency?"**
- Say: no. 12.17 is processed frames per second; the detector ran 6.77 calls per second in minutes 5 to 20 and intermediate frames reuse the last TTC. Capture-to-audible latency was not measured, and the hot runs (9.80 and 5.17) lost the marginal warning at 560 s.

**30. "Two systems alert 0.4 s apart on different vehicles; your matcher gives both the same label. What is the validity of the comparison?"**
- Say: the matcher takes the nearest label within 1 s and does not verify that the label refers to the vehicle selected by that onset. The two counting conventions test sensitivity to missing labels, not to mismatched targets, and kappa 0.990 is an owner review concordance. So the false rates and strict PPV of the comparison are descriptive, and a blind onset-by-vehicle audit is the missing step.

**31. "OADAS_A: 26.9 minus 39.5 is -12.6 per hour, but your paired estimate is -8.1. Which is right?"**
- Say: both. The pooled rates are over each system's own scored time; the paired estimate is the mean over the segments both systems cover. Segment pairing does not prove identical scored time within a segment, so the same-footage claim is limited to the same source recordings.

**32. "Which output runs at 10 Hz, on which build?"**
- Say: processed frames per second of the replay (12.17, minutes 5 to 20, three cool-start runs on one clip); the detector gave 6.77 calls per second, so fresh TTC updates are at most that. Phone runs record model hashes, not an app commit, so the build is not pinned by this report.

**33. "Show that no D-d training frame is in the 11 warning segments."**
- Say: I cannot; there is no frame-to-segment crosswalk. Fold B was left out of the stated D-d fine-tune but opened many times in development, with provisional labels and one seed per arm. The warning evaluation is therefore not shown to be free of training footage.

**34. "Is the 9.4 per hour of the lead swap the effect of the selector on the device?"**
- Say: no. The swap replays fixed input logs; on the device the lead also drives the detection schedule, so the effect with a responding scheduler was not measured.

**35. "The imminent tier's audible false rate of 9.75 per hour: which system, and does it pass?"**
- Say: 9.75 is S0 (S12 is 8.40). It passes the 13.1 limit as a point estimate; the upper bound 14.00 does not.

## Strengths to lead with
- Negative results kept and counted (43 candidate rows, one positive, flagged as hypothesis).
- Root cause measured and a one-factor ablation (9.4 per hour, CI 3.0 to 17.4).
- Biases disclosed at the point of the claim (selection, non-blind labelling, comparison advantages, counting conventions).
- A real deployment with thermal behaviour and a PC-to-phone attribution.

## Weaknesses to own, not defend
- One driver, one city, 4.3 hours, no hold-out.
- S12 default rests on an author decision and a selection among 14 rows on reused segments.
- The threat flag (kappa 0.070) and no miss rate.
- Hot-phone frame rate (outside the registered T10), replays only.
- Targets not met (A1, K1, T15).
