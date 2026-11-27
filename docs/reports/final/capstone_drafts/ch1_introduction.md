# Chapter 1. Introduction

A forward collision warning (FCW) that runs on one phone camera is hard to make trustworthy. This chapter explains why, states the four research questions that the report asks about it, and lists what the report contributes and what it does not claim.

## 1.1 Problem and motivation

A forward collision warning tells the driver that the vehicle ahead is closing fast enough to need action. Production systems use radar and a calibrated camera. This report studies the opposite end of the cost scale: a single camera on a mid-range phone (a Samsung Galaxy A73) that runs the whole chain on the device, from lane and vehicle detection to the warning sound. Such a system could reach drivers who will never buy a radar car. It is also easy to get wrong in the way that matters most to a user: it warns when nothing is wrong.

A warning that is often false is not a harmless nuisance. Drivers who meet false alarms learn to ignore or switch off the system, and the alarm then fails when it is needed [Parasuraman1997]. For this reason the quality of an FCW is not one number. It is the pair formed by the warnings that were right and in time, and the warnings that were wrong. This report counts both, with a published definition of a valid warning: a warning is valid when a vehicle is in the actual or intended forward path of the host vehicle at the moment of the warning, as in the field operational test of the Integrated Vehicle-Based Safety Systems programme [IVBSS2011].

## 1.2 Why the problem is hard

Four difficulties shape the work.

1. *One camera gives no direct range.* Distance and time to collision (TTC) are inferred from the size of the vehicle in the image and from the road geometry, so they carry error that grows with distance and with unusual vehicles such as two-wheelers.
2. *Which vehicle is the lead?* The warning must follow the vehicle in the host's path. A vehicle in the opposite carriageway, or in the next lane, can look as close as the lead and close faster. In our data this confusion is the largest source of false warnings.
3. *The phone is a constrained computer.* Detection and lane models share a phone processor, and the phone throttles under sustained load, so the frame rate that holds on a cool phone does not hold on a hot one.
4. *There is almost no ground truth on real roads.* True range and true danger are not recorded on a phone drive. Warnings must be judged by a person who watches the video, on a small amount of data from one driver and one city.

![Figure 1.1. Why does a vehicle in the opposite carriageway cause a false warning? Concept sketch, not measured data: the ego-lane polygon extends ahead of the ego car, an oncoming vehicle on the other side of the median falls inside it, and the closing speed makes its time to collision short.](charts/fig_teaser.png)

![Figure 1.2. What do the warnings of the shipped app look like on the A73 drive? Selected frames (not measured data) with faces and licence plates blurred by EgoBlur: (a) a level 1 warning on a lead vehicle that the owner labelled valid with a threat developed; (b) and (c) level 1 warnings that the owner labelled invalid.](media/fig_qualitative.jpg)

## 1.3 Research questions

The report asks four questions. They are answered in the order given, in Chapters 4 and 5, and summarised in Chapter 6.

- **RQ1 (false warnings).** Which signals reduce false warnings without losing real threats?
- **RQ2 (limits).** Where does a threshold-based FCW on one camera lose warning time, and how far is it from a published test standard?
- **RQ3 (comparison).** How does the pipeline compare with open-source systems when all are run under one protocol?
- **RQ4 (feasibility).** Can a single-camera pipeline run in real time (the 10 Hz target) on a mid-range phone?

## 1.4 Approach

We built a complete pipeline (Chapter 3) and then treated its warning quality as a pre-registered experimental programme. Each candidate change, its data, metric, gate and decision rule was written into a self-maintained protocol file before it was scored. Post-hoc choices and one owner override are flagged where they occur (Section 3.4) and listed in Appendix A. The programme ran as 76 numbered amendments ("amendments") on a phone drive in Ho Chi Minh City, with leave-one-segment-out selection, paired bootstrap intervals and tests on the device in A-B-B-A order. Most experiments failed their gates, and the report keeps those results because they are the evidence for what does not work.

## 1.5 Contributions

- **C1. An end-to-end pipeline with a measured deployment.** A detector on the phone GPU, a lane model on the phone neural processor, range, TTC, lead selection and a two-level warning, with its frame rate, thermal behaviour and the gap between the PC reference and the phone (Chapters 3 and 5).
- **C2. A root-cause analysis and a pre-registered record.** Most false warnings are oncoming or adjacent vehicles swallowed by the ego-lane polygon, and 76 self-registered amendments (about 43 candidate fixes), mostly negative, map what does and does not remove them (Section 4.3).
- **C3. One positive result.** An offline map gate (S12) passed its registered gate (leave-one-segment-out score +6, none of 87 valid threats lost); a post-hoc paired bootstrap puts the reduction at 2.02 false level-1 warnings per hour (95 % interval 0.42 to 3.84; 26.2 to 24.2 per hour). It is the best of the 14 rows of Table C.4.13 (of 43) that were scored on the same reused test segments, so it is a hypothesis for a new drive; every filter built on the image failed its gate (Section 4.3).
- **C4. A same-protocol comparison and a one-factor ablation.** Six open-source projects (eight system rows over two tiers), our PC replay OURS_PC and OURS are run on the same frames, calibration and scorer. OURS has the most valid-threat onsets (97) but more false warnings per hour than six of the nine other rows, and than a naive box-scale TTC baseline on the same phone; changing the lead-selection rule, the one factor varied, lowers false warnings on the phone path (26.9 to 17.5 per hour) at the cost of valid-threat onsets (97 to 53) (Section 4.5).

## 1.6 Scope and what is not claimed

The report covers the AI part: perception, warning logic, evaluation and on-device deployment. It does not cover the user interface, packaging or service engineering.

All labelled real-road drive data come from one phone, one mounting, one driver and one city, in daytime (the object pack adds 197 frames of a second dashcam, 129 of them dark): 11 test segments of 2.98 hours and 4 development segments of 1.33 hours. One person labelled the first half of the warnings; a second person labelled the other half and the first person reviewed it. The review concurs with the second labeller on whether a warning is valid or invalid (Cohen's kappa 0.990; a review concordance, since the owner saw the labels) but almost not at all on whether a threat developed (kappa 0.070), so every metric that uses the threat flag depends on the labeller. The leave-one-segment-out test of the one positive result uses data already seen during development; it has not been repeated on a new drive. Data protection and consent are described in Section 3.6. We therefore make no claim that the pipeline is safe, and no claim about imminent-collision warnings on real roads, where only 5 labelled threats were imminent.

## 1.7 Outline

Chapter 2 reviews lane detection, object detection, tracking, monocular range, TTC and the open-source systems, and states the gap. Chapter 3 describes the pipeline and the evaluation method. Chapter 4 reports the data and protocol (4.1), perception results (4.2), the false-warning study (4.3, RQ1), the limits of warning time and closed-loop simulation (4.4, RQ2), and the comparison with open-source systems (4.5, RQ3). Chapter 5 reports the deployment on the phone (RQ4). Chapter 6 answers the four questions and lists the limits and future work. The appendices hold the register of experiments, the traceability of numbers, moved tables, terms and discrepancies, and reproduction notes.

A single-camera phone FCW is judged by valid and false warnings together, with the IVBSS definition of a valid warning. The questions are false-warning reduction (RQ1), warning-time limits (RQ2), comparison with open-source systems (RQ3) and feasibility on a phone (RQ4). The data are one driver, one city and about 4.3 hours, so the claims are bounded by that scope.
