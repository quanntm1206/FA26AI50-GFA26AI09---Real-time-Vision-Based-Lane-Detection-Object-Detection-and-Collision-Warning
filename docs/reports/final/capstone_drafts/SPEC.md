# SPEC — rewrite of the AI thesis report (supersedes WRITING_BRIEF.md where they differ)

Owner decisions (2026-11-26): AI part only; 60-70 pages (~23k words body, hard cap 26k); replaces the 17/11 report completely; English, IEEE style; one docx (6 chapters + appendices at the end); internal source tags stay in the markdown but are stripped from the docx and collected in Appendix B; negative results = one summary table in the body + detail in an appendix; one clean style (no faculty template).

## 1. Story (one paragraph, every chapter serves it)
A single-camera pipeline runs in real time on a mid-range phone (RQ1) but warns falsely too often, mainly because oncoming or adjacent vehicles are swallowed by the ego-lane polygon (RQ3). Of 75 pre-registered experiments only the offline map gate S12 reduced false warnings without losing real ones; the remaining limit is the warning threshold more than perception (RQ2). A fair comparison with open-source systems shows a recall-versus-false-warning trade-off: OURS catches the most valid threats but warns falsely more than 6 of 9 other systems; a one-factor ablation shows that the lead-selection rule is the factor with a measurable effect (RQ4).

Research questions (final, as in README): RQ1 which signals reduce false warnings without losing real threats; RQ2 limits of the warning rule and timing; RQ3 how OURS compares with open-source systems under one protocol; RQ4 feasibility on the phone. (Or move SPEC.md, WRITING_BRIEF.md, HANDOFF.md, NOTES_FOR_EDIT.md to archive/.)
Contributions: C1 an end-to-end phone pipeline with a measured deployment; C2 a root-cause analysis and a pre-registered record of 75 experiments (mostly negative); C3 the S12 map gate, the only positive result; C4 a fair comparison protocol with results and a lead-rule ablation.

## 2. Chapters and budgets (words of body text, tables and figures in the body)

| Chapter | Source drafts | Words | Tables | Figures |
|---|---|---|---|---|
| Abstract + contributions | new | 400 | 1 (RQ-claim-evidence) | 0 |
| 1 Introduction | new (+ ch2 2.1) | 1500 | 0 | 1 (qualitative) |
| 2 Background and related work | ch2 | 2000 | 2 | 0 |
| 3 System and method | ch3 | 4300 | 5 | 4 (D1, D2, D4, D5 distance-TTC module) |
| 4.1 Data, splits, protocol | ch4a 4.1-4.4, 4.6 | 1000 | 3 | 1 (D3) |
| 4.2 Perception results | ch4a 4.7-4.10, 4.12 | 3100 | 5 | 2 (distance/TTC ladder, qualitative) |
| 4.3 False-warning study (RQ3) | ch4b 4.B.1-8, 11-13 | 3300 | 4 | 3 |
| 4.4 Warning-time limits and CARLA (RQ2) | ch4b 4.B.9-10, 16 | 1500 | 2 | 2 |
| 4.5 Comparison with open-source systems (RQ4) | ch4c | 3200 | 5 | 3 |
| 5 On-device deployment | ch5 | 2750 | 4 | 4 (incl. app storyboard) |
| 6 Conclusion | new | 1000 | 1 | 0 |
| Appendices A-E | appendix_amendments + moved tables | free | free | free |

A writer may be 10 % under budget, never over. Tables and figures not listed in the writer's package go to the appendix or are cut.

## 3. Style rules (hard)
1. Open every chapter with 2-3 lines "What this chapter answers" and close it with a boxed "Findings" (a markdown blockquote starting `> **Findings.**`) of at most 3 bullets. Every section opens with its claim, then the evidence.
2. Every table and figure answers ONE question, stated in its caption ("Table 4.3. Does X ...?"); each belongs to exactly one chapter. No table or figure repeats another's numbers (use a cross-reference).
3. Number words: write numbers with the precision of the source, units always; intervals as `[lo, hi]` or `95 % CI lo to hi`.
4. Claims language: never "better", "robust", "safe", "state-of-the-art" unless the registered gate said PASS for exactly that claim. A claim whose interval bound is within 0.5 of 0 is written as "borderline".
5. Define a project term on first use; in the body use at most these internal names: shipped stack (S0), map gate (S12), on40 gate, v2m range, ekf_h TTC, geo_hold lead, D-d detector, tier A / tier B, LOSO, ABBA, OURS, NAIVE. All other names (S2-S11, S13-S16, F13, E4, R30, amendment N ...) appear only in tables and appendices; `amendment N` is written in table rows and captions, not in headings or running text.
6. Internal source tags: keep `[src: <repo-relative path>#<key or Lnn>]`, at most one per paragraph or table (not per number), using paths inside this repository (docs/..., scripts/...). A file outside the repository (E:/, F:/, G:/) is cited only with its `MANIFEST.json` path if copied to docs/reports/final_RP_data, else `[src: offrepo:<name>]` and listed in Appendix B. IEEE references use `[n]` keys from `frag/*_refs.md` (renumbered at the end). No tags of the form C:/Users/Admin/... scratch files.
7. No `{{...}}`, no `<!--changed:-->`, no "draft", "pending", "not yet" text. Unknown value: omit the claim or state it as a limitation. Never estimate.
8. Negative results are results: rule, gate, number, verdict. One summary table in 4.3 (columns: candidate, registered rule and gate, result, verdict); detail in Appendix C.
9. Privacy: no GPS coordinates; A73 images only with owner-confirmed masking of plates and faces.
10. Read-only on experiments: no training, scoring or test-set opening. Generated tables come from `scripts/ext75/ch4c_tables.py` or a new script, never typed by hand when a JSON source exists.

## 4. Resolved contradictions (use these wordings)
- KITTI sequence sets: three sets exist and each use names its set. 21 = the PC replay of amendments 14 and 15 (all 21 Tracking training sequences, descriptive); 16 clips = the phone replay (amendments 16, 17, 19); 18 = the 17/11 integrated-pipeline evaluation, which excluded sequences 0018 and 0019 because they share 66 % and 60 % of their frames with the Object test day. The exclusion applies to that 17/11 evaluation only.
- Phone false warnings 2.69 → 1.637 per minute: the same 16 phone KITTI clips without and with the on40 gate (amendment 16, then the later default D-d + v2m + ekf_h).
- Detector loss: the student detector loses 0.0444 mAP50 under the same scoring script (0.6073 → 0.5629, CI [-0.0641, -0.0247]); the headline values 0.6303 and 0.5748 come from different scorers and are not subtracted.
- TTC detector effect: D1 vs YOLOv10s in the 17/11 integrated pipeline (18 sequences) = -0.185 s; D1 vs the model labelled `base` in the W0 detector-only study (21 sequences) = +0.070 s. Different pairs, both reported, in one sentence.
- "A gate is never relaxed": write "no gate was relaxed after its result was seen, with one disclosed exception: S12 was made the app default although its ABBA run failed, by owner decision (amendment 59)". Appears once in 3.4 and once in 4.3.
- Counting S0: 26.2 invalid per hour (amendment 58 count) and 26.9 (amendment 75 count with gap-filled onsets and all owner labels) are different counts of the same stack; each table states which count it uses.
- OURS build: the phone runs record model hashes only (detector d830bc82..., lane 71ff14e1...), not an app commit; stated as a limitation.

## 5. Canonical numbers
`canonical_numbers.json` (generated by `scripts/make_canonical_numbers.py` from the final score files) is the single source for headline numbers. A body number that is also in it must equal it; `scripts/check_numbers.py` enforces this.

## 6. Figure and table conventions
- Figures are `charts/fig_<id>.png` (<= 300 KB, 300 dpi at 16 cm width), made by `charts/fig_<id>.py` from `charts/data_<id>.csv`; the markdown line is `![Figure 4.3. caption](charts/fig_<id>.png)` followed by a one-line source note. Colours: OURS = dark blue, tier B = grey-blue shades, tier A = orange shades, OP/FP = green; the same system keeps the same colour in every figure.
- Tables are GitHub markdown with a caption line `Table N.M. <question>?` above and a `Source:` line below.
- Numbering: chapters 2, 3, 5 number per chapter (Table 3.2, Figure 5.1); the sections of Chapter 4 number per section (Table 4.3.2, Figure 4.5.1) because different writers own them. A cross-reference is written "Table 4.3.2". Chapter 4 files: ch4a = sections 4.1 and 4.2 (starts with `# Chapter 4. Experiments and results` and the chapter-level "What this chapter answers"), ch4b = sections 4.3 and 4.4, ch4c = section 4.5; sections use `##`. Each section ends with its own `> **Findings.**` box.
- Word budgets are measured by `python scripts/check_budget.py` (prose only: tables, figure lines, tags and comments excluded); tables and figures have their own budgets.

- 2026-11-27: chapter boxes removed (paper voice); project code is FA26AI50; docx file name FA26AI50_Thesis_AI_draft.docx.
