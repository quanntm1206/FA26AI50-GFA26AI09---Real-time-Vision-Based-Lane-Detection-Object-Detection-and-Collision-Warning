# Numbers that changed since the Task 2 reports

Baseline: `Bao_cao_Object_Task2_FA26AI71_v2_7lop.md` (numbers frozen 2026-10-28). Current values: `D:\FA26AI71_d4\d5\gt4_table_v1.json`.
Both are correct for their ground truth: the report used GT3c, and GT4 (2026-10-29) adds agent verdicts on 2619 candidate clusters. The final report must name the GT next to each number.

| Item | Report (GT3c) | Now (GT4) | Action |
|---|---|---|---|
| AP7 D1, fold A | 0.609 | 0.449 | Quote GT4, explain the drop |
| AP7 D1, fold B | 0.598 | 0.436 | Same |
| AP7 D4-7c, fold A | 0.649 | 0.490 | Same |
| AP7 D4-7c, fold B | 0.660 | 0.489 | Same |
| D4-7c − D1, fold A | +0.040 [−0.009, +0.109] | +0.041 [−0.002, +0.090] | Conclusion unchanged: CI still contains 0 |
| D4-7c − D1, fold B | +0.063 [+0.033, +0.091] | +0.053 [+0.028, +0.074] | Conclusion unchanged: CI above 0 |

Sensitivity GT4s (sure-only verdicts): +0.048 [−0.003, +0.111], +0.065 [+0.034, +0.092].

Why AP7 fell: GT4 mined candidates at conf >= 0.15 but scores at conf >= 0.25. Of 1687 added objects, 1378 have best member conf < 0.25 and 1445 have no same-label member at conf >= 0.25 (`small_box/gt4_additions_v1.json`). The cause is the operating threshold, not small boxes. The gap between models holds.

## Wrong statement to fix
Section 5 of the Object report says the data is all daytime, from 1 day. Not so: 129 of the 597 eval frames (61 fold A, 68 fold B) are dark dashcam frames (mean brightness of the top half < 60), and a sampled one is stamped 2022-10-02 18:35 by a Polaroid B305. The dashcam source is a different device and date from the A73 drive of 2026-10-04.

## Corrections from reading the papers in full (2026-11-01)
| File | Now | Should be | Source |
|---|---|---|---|
| Lane report v2, lines 26, 240, 266 | LaneATT-R18 paper 75.13, gap −0.18 | Name the source. LaneATT paper: 75.09, gap −0.14. CLRNet re-measure: 75.13 | LaneATT Table 3 p. 7; CLRNet Table 1 p. 6 |
| Lane report v2, lines 218, 220, 280, 637 | CLRNet lr 6e-4, batch 24 read as the paper's | Mark as repo config. Paper: AdamW lr 1e-3, no batch size | CLRNet p. 5 |
| Lane report v2, lines 218, 228 | UFLD SGD 0.1, multi-step, "paper recipe" | Mark as repo config. Paper: Adam, cosine, lr 4e-4 | UFLD p. 10 |
| Object report v2, lines 42, 594 | Geiger cited for KITTI Tracking | Cite the KITTI website; the paper has no tracking benchmark | Geiger p. 7 |
| Object report v2, line 121 | RFS t = 0.2 "per LVIS" | State that t = 0.2 is our choice; LVIS picks t = 0.001 | Gupta Table 3b p. 10 |
| Object report v2, section 3 | RFS gain "within noise" | V3 has one seed, so this is unproven | Report table, Gupta |

Not errors: UFLD parity 0.883 is validation v1 and 0.935 is v2. The vault note `open-gaps-research-map` row 4 cites the whitepaper for entropy and percentile calibration, which the whitepaper does not test. Its UFLDv2 gate F1 >= 0.75 is above the paper's R18 value of 74.7. Those are plan items, and no Zero-DCE run exists.

Not read in full: Stein 2003 (no open copy) and Canny 1986 (paywalled). Both stay abstract-level, so do not quote numbers from them.

## Not stale, but do not compare directly
- Detector latency: the report gives 6.3 / 7.7 ms on RTX 4060; `w4/bench_d1_*_fp16.json` gives 5.65 / 7.56 ms p95 on RTX 5060 Ti.
- `docs/reports/review2/Object_Review2_FA26AI71.md` froze its numbers on 2026-10-23, so use the Desktop v2 report as the starting text instead.

## Open items from the Task 2 reports
- YOLOv10-N on A73 still has 64 unreviewed boxes.
- Cohen's κ is still missing: the blind sample `d5_blind_v1.json` waits for the user.
- Full-system FPS is still 17.9 against the 29.5 target.
- Image duplicate check still uses dHash only (44/597 frames have a near match in the pool).

To be filled after Part W: R1, R3, R5 rows and any D1 re-score on GT4w2.
