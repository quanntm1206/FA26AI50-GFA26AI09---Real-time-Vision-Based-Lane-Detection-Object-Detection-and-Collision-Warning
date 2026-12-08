# Chapter 1. Introduction

A phone-based forward collision warning (FCW) system must identify which vehicle is in the driver's path and decide whether it is closing fast enough to warrant an alert. This thesis tests how a single-camera system handles those decisions and whether a mid-range phone can run it at the required frame rate.

## 1.1 Problem and motivation

A forward collision warning tells the driver that the vehicle ahead is closing fast enough to need action. Production systems use radar and a calibrated camera. This report studies the opposite end of the cost scale: a single camera on a mid-range phone (a Samsung Galaxy A73) that runs the whole chain on the device, from lane and vehicle detection to the warning sound. Such a system could reach drivers who will never buy a radar car. It is also easy to get wrong in the way that matters most to a user: it warns when nothing is wrong.

A warning that is often false is not a harmless nuisance. Drivers who meet false alarms learn to ignore or switch off the system, and the alarm then fails when it is needed [Parasuraman1997]. The quality of an FCW is therefore not one number but a pair: the warnings that were right and in time, and the warnings that were wrong. On the recorded drive this report counts invalid onsets and onsets labelled valid with a threat developed, with a published definition of a valid warning. Validity is a judgement about the vehicle's path, not a finding that the warning was necessary or timely; the drive provides no reference for missed threats, and warning timing is evaluated in simulation. A warning is valid when a vehicle is in the actual or intended forward path of the host vehicle at the moment of the warning, as in the field operational test of the Integrated Vehicle-Based Safety Systems programme [IVBSS2011].

## 1.2 Why the problem is hard

Four difficulties shape the work.

1. *One camera gives no direct range.* Distance and time to collision (TTC) are inferred from the size of the vehicle in the image and from the road geometry, so they carry an error that grows with distance and with unusual vehicles such as two-wheelers.
2. *Which vehicle is the lead?* The warning must follow the vehicle in the host's path. A vehicle in the opposite carriageway, or in the next lane, can look as close as the lead and close faster. In the labelled development subset, vehicles outside the ego path but inside the estimated ego-lane polygon were the dominant source of invalid onsets (Section 4.3.2, Figure 4.3.1); Figure 1.1 illustrates the mechanism.
3. *The phone is a constrained computer.* Detection and lane models share one phone processor, and the phone throttles under sustained load, so a frame rate that holds on a cool phone does not hold on a hot one.
4. *There is almost no ground truth on real roads.* True range and true danger are not recorded on a phone drive. Warnings must be judged by a person who watches the video, on a small amount of data from one driver and one city.

![Figure 1.1. Why does a vehicle in the opposite carriageway cause a false warning? Concept sketch, not measured data: the ego-lane polygon extends ahead of the ego car, an oncoming vehicle on the other side of the median falls inside it, and the closing speed makes its time to collision short.](charts/fig_teaser.png)

Figure 1.2 shows what these warnings look like on the recorded drive.

![Figure 1.2. What do the warnings of the shipped app look like on the A73 drive? Selected frames (not measured data) with faces and licence plates blurred by EgoBlur, a tool that detects and obscures faces and licence plates: (a) a level 1 warning on a lead vehicle labelled valid with a threat developed; (b) and (c) level 1 warnings labelled invalid.](media/fig_qualitative.jpg)

## 1.3 Research questions

The report asks four questions. They are answered in the order given, in Chapters 4 and 5, and summarised in Chapter 6.

- **RQ1 (false warnings).** Which candidate signals suppress owner-labelled invalid onsets while retaining the baseline onsets labelled valid with a threat developed on the recorded A73 drive?
- **RQ2 (limits).** Where does a threshold-based FCW on one camera lose warning time, and how far is it from a published test standard?
- **RQ3 (comparison).** How does the pipeline compare with open-source systems when all are run under one protocol?
- **RQ4 (feasibility).** Can a single-camera pipeline run in real time (the 10 Hz target) on a mid-range phone?

## 1.4 Approach

The pipeline of Chapter 3 joins published components, and its warning quality was studied as a self-registered experimental programme. The team used a self-maintained, version-controlled file to record candidate changes, data, metrics, gates and decision rules, generally before the corresponding runs. The file is self-maintained and carries no independent time stamp, so the report flags every post-hoc choice and the one owner override where it occurs (Section 3.4) and lists the protocol entries among them in Appendix A. An amendment is a numbered, dated entry of the protocol file, and a lettered addendum is a later entry attached to it (Appendix A). The owner is the project owner, who designed the rules, labelled the onsets and decided disputed labels; the independence of the labelling is discussed in Section 3.4. The programme ran as amendments numbered 1 to 76 on a phone drive in Ho Chi Minh City, with leave-one-segment-out selection, paired bootstrap intervals and tests on the device in the order default, candidate, candidate, default (A-B-B-A, ABBA). Most experiments failed their gates. The report keeps those results because they are the evidence for what does not work.

## 1.5 Contributions

- **C1. An end-to-end pipeline with a measured deployment.** A detector on the phone GPU, a lane model on the phone neural processor, range, TTC, lead selection and a two-level warning, with its frame rate, its thermal behaviour and the gap between the PC reference and the phone (Chapters 3 and 5). The shipped variant F13 met the registered 10 Hz processed-frame target in cool-start replay on one Galaxy A73 and one clip; two separate hot runs, outside that protocol, averaged below 10 frames per second.
- **C2. A root-cause analysis and a self-registered record.** In the labelled development subset, most false warnings are oncoming or adjacent vehicles inside the ego-lane polygon. The register records the outcomes of 43 candidate rows; the development audit does not establish which mechanism dominates on the 11 evaluation segments (Section 4.3).
- **C3. One positive result, offered as a hypothesis.** An offline map gate (S12) passed its registered leave-one-segment-out gate on the 11 test segments (score +6; none of 87 valid-threat onsets lost; its on-device test failed and it became the default by author override). Under the counting used, the observed reduction was 2.02 false level-1 onsets per hour (26.2 to 24.2; post-hoc paired-bootstrap 95 % interval 0.42 to 3.84), and the interval was not checked under both counting rules of Section 3.4. S12 is the best of 14 rows (of 43) scored on the same reused test segments, without correction for multiple comparisons, so it is a hypothesis for a new drive. Every filter that relied on image cues alone failed its gate on the A73 data (Section 4.3).
- **C4. A same-protocol comparison and a one-factor ablation.** The PC mirror of the shipped pipeline (OURS) is compared with nine other configured rows derived from six open-source projects and our separate PC pipeline; the rows use a common scoring protocol and calibration on the same drive, but coverage differs, several project rules are reimplementations, and OURS was adapted using data from this drive. OURS has the highest count of valid-threat onsets (97; not measurably above LYNE, SDI, VCA_A or, on six segments, PHONE_NAIVE); most of them were labelled in non-blind sessions, which risks biasing the comparison (direction and size not measured). It also has the second-highest observed false-onset rate (26.9 per hour; eight of the nine other rows have lower point estimates and six differences meet the unadjusted paired-bootstrap rule). In a separate six-segment phone-to-phone comparison the pessimistic rates were 30.0 invalid onsets per hour for PHONE_OURS and 14.7 for PHONE_NAIVE; the optimistic paired interval was not reported, so this contrast does not establish a difference under the two-counting rule. Changing only the lead-selection rule lowers false warnings on the phone path from 26.9 to 17.5 per hour, at the cost of scorer-labelled valid-threat onsets (97 for OURS against 57 for V1; Section 4.5).
- **C5. A decomposition of warning-time loss.** An oracle ladder in CARLA compares elapsed warning lead time before impact across threshold design, perception and estimation. A separate audit compares true TTC at audible onset with published NHTSA timing benchmarks (Section 4.4).

## 1.6 Scope and what is not claimed

The report covers the AI part: perception, warning logic, evaluation and on-device deployment. It does not cover the user interface, packaging or service engineering.

All labelled real-road drive data come from one phone, one mounting, one driver and one city, in daytime (the object pack adds 197 frames of a second dashcam, 129 of them dark). They comprise 11 test segments of 2.98 hours and 4 development segments of 1.33 hours. The S0 and S12 test labels are the owner's alone; in the comparison, a second person labelled half of the clusters and the owner reviewed them. The review concurs with the second labeller on whether a warning is valid or invalid (Cohen's kappa 0.990; a review concordance, since the owner saw the second labeller's labels) but almost not at all on whether a threat developed (kappa 0.070), so every metric that uses the threat flag depends on the labeller. The leave-one-segment-out test of the one positive result uses data already seen during development and has not been repeated on a new drive. Data protection and consent are described in Section 3.6. We therefore make no claim that the pipeline is safe, and no claim about imminent-collision warnings on real roads, where only 5 labelled threats were imminent.

## 1.7 Outline

Chapter 2 reviews lane detection, object detection, tracking, monocular range, TTC and the open-source systems, and states the gap. Chapter 3 describes the pipeline and the evaluation method. Chapter 4 reports the data and protocol (4.1), the perception results (4.2), the false-warning study (4.3, RQ1), the limits of warning time and closed-loop simulation (4.4, RQ2) and the comparison with open-source systems (4.5, RQ3). Chapter 5 reports the deployment on the phone (RQ4). Chapter 6 answers the four questions and lists the limits and future work. The appendices document the experiment register, the sources of the reported results and the material available for reproduction.
