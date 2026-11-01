# D5: pre-registration draft (2026-11-01)

Status: **draft, not started**. Training needs the user's go after E5. Plan source: vault note `2026-10-25-d5-plan-human-pack-v2-early-nov`.
Sections marked "after W2" are fixed when `w2_decision.json` exists, and before any D5 training.

## Question
Does a fine-tune with every human-reviewed label available (`human_pack_v2`) beat D1 on Vietnamese data in both folds, measured on
a ground truth that no model proposed?

Why it can still gain: D4 and D4-7c trained on labels with unlabelled far cars, which act as background. D4-7c has fewer true
positives than D1 under 25 px on both folds (fold A under 16 px: 290 against 342; `small_box/size_table_v1.json`).

## Prerequisites, in order
| # | Item | Owner | State |
|---|---|---|---|
| 1 | Blind review of 100 agent verdicts, `d5/blind_v1/d5_blind_v1.html` | user | waiting |
| 2 | Agent-human agreement by `object_rv2/d5_labels/agreement.py` | Claude | after 1 |
| 3 | Scoring ground truth, see below | user + a second annotator | pilots 1 and 2 failed; hand labels needed |
| 4 | `human_pack_v2` merge and leak test | Claude | not started |
| 5 | W2 and R5 verdicts | Claude | R5 finishing |
| 6 | E5 finished, GPU free, about 24 h | Claude | E5 waits on 5 |

## Ground truth for scoring
Decided before any D5 model exists, and frozen by sha256 before training:

- **Preferred:** independent human labels of the 597 eval frames (CVAT, about 5-6k boxes), with kappa on about 100 frames between 2 people.
- **GT5 agent labels are not available.** The 30-frame pilot failed its gate on 2026-11-01: recall 0.61 (gate 0.85), median IoU 0.77, class
  agreement 0.93, on `d5/gt5_agent/pilot/pilot_score_v1.json`. 46 of the 57 missed truths lay inside the labellers' ignore regions.
  A new pilot needs a new rule, fresh frames, and the user's go.
- **GT5 pilot 2 (user's go by plan approval, 2026-11-02), rule fixed before labelling.** The pilot 1 misses point at the ignore rule: 136/147 truths were
  boxed or inside an ignore region. New rule (`d5/gt5_agent/LABELLING_RULES_v2.md`): box every object >= 25 px, dense traffic included; unsure objects are still
  boxed with `sure: false`; ignore regions hold objects under 25 px only. 30 fresh frames from the 567 unlabelled, stratified as in pilot 1, same gate: recall
  >= 0.85, precision >= 0.85, median IoU >= 0.70, class agreement >= 0.85, against the same reference with adjudication of unmatched boxes.
  Pass: label the other 537 frames and redo the 30 of pilot 1. The result is a CVAT pre-label for the user to correct (`human_verified=false`), not a scoring
  truth by itself. The user also labels 100 frames from scratch with no pre-label, to measure agreement and anchoring. Fail: stop for good, record the negative
  result, and label by hand.
- **GT5 pilot 2 failed its gate on 2026-11-02, so agent labelling is closed.** Recall 0.69 (gate 0.85), median IoU 0.79, class agreement 0.89 on
  `d5/gt5_agent/pilot2/pilot_score_v1.json`. Precision was not adjudicated: recall already fails, and 194 of 321 boxes are unjudged. Recall by truth height: 25-48 px 31/55,
  48-96 px 36/51, 96 px and up 56/71, so large objects fail too. Of the 54 misses, 13 lie in ignore regions and 26 have an agent box at IoU 0.3-0.5. The rule is not tuned
  further. No more frames are labelled and agent boxes are not used as CVAT pre-labels. Scoring truth needs hand labels.
- **Without human labels:** D5 is reported as exploratory on GT4w2 and no decision is taken.

Rule: objects of height >= 25 px are truths, smaller objects are ignore regions (a prediction matching
one counts as neither TP nor FP). 25 px comes from the KITTI Moderate level on the benchmark website (Geiger 2012 itself states only 40 px), because the pixel gate of the small-box study selected no cut.

Metric note: GT4 mined candidates at conf >= 0.15 but scores at conf >= 0.25, so 1445 of its 1687 additions cannot be matched by any
scored box (`small_box/gt4_additions_v1.json`). An exhaustive GT avoids this. AP values across ground truths are not comparable.

## Data
- `human_pack_v2`: per frame, merge the original review, D4 unjudged, D4.2, the 2026-10-25 reviews and the 2026-10-28 D4-7c review. If the
  independent labels exist, they replace these for their frames.
- Fold discipline: labels of fold A frames train only the "train fold A" run, tested on fold B, and the reverse.
  A test must fail when any frame of the test fold is in the training list.
- Agent verdicts (GT4) are **not** training labels in the primary arm: the blind check has not validated them.
- Embargo of 850 frames stays sealed. BDD test stays unused.

## Arms
Recipe as D4-7c: parent D1, 12 epochs, lr0 0.002, imgsz 960, h_repeat 10, s_repeat 2, ignore mask on.
2 folds x 3 seeds (17, 29, 43).

| Arm | Change | Role |
|---|---|---|
| D5 | `human_pack_v2` | Primary |
| D5-noS | no silver (s_repeat 0) | Ablation, seed 17 per fold |
| D5-ig25 | training boxes under 25 px become ignore | Ablation, seed 17 per fold |
| D1, Control | existing runs, re-scored | Comparators |

Class set (after W2): 7 classes if R5 is NO-WIN, 5 classes `[1,2,3,4,6]` if WIN.
If W2 picks a winner other than D4-7c, its one change joins the recipe, and that is recorded here before training.

## Decision rule
Primary metric: AP7, or AP5 if R5 is WIN, at conf >= 0.25, IoU 0.5, remap on.

**Accept D5 for the runtime** when all hold:
- D5 - D1 (3 seeds each) has CI95 > 0 in both test folds: paired session-cluster bootstrap, 2000 draws, seed 17.
- D5 >= Control in both folds, point estimate.
- BDD val mAP50 on the same classes falls by at most 1 point against D1.
- KITTI no-harm with `box_for_ttc.py`, same rule as W2.
- Car recall under 48 px does not fall by more than 2 points against D1 in either fold. This guards the D4 weakness.

Otherwise the runtime keeps the current model. Report pooled estimate, fold heterogeneity, per-class AP and the ablations either way.

## Stated in advance
- Same-day, single-city data; 2 folds; 11-12 clusters per fold.
- Gain may be small: the human-only ablation matched D4 with about 300 frames per fold.
- Embargo is opened once only, after a final model is frozen, and that is outside this plan.
