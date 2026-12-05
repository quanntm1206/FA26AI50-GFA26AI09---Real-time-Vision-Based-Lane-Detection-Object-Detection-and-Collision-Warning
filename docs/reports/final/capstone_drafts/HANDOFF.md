# HANDOFF — FA26AI71 thesis AI part (historical note, state 2026-11-26; superseded by the final report)

Branch `final_RP` (same content as tooling/feat-capstone-app-drafts). Read WRITING_BRIEF.md first (rules: every number `[src:]`, placeholders, no experiments).
Approved plan: 6 Faculty chapters, English, IEEE, extend the 17/11 report, AI part only (no SE sections and no SE placeholders: owner decision 2026-11-26), all data charts drawn by code,
professor review deferred until placeholders are filled.

## Done
ch2_background (3.4k words), ch3_method (7.2k), ch4a_perception (8.5k), ch4b_warning (11.5k), ch4c_comparison_a75 (4.9k), ch5_deployment (6.3k),
appendix_amendments (4.9k), report_inputs/ (A-D answers for Khang + MANIFEST.json), charts/data_*.csv, frag/<writer>_{glossary,placeholders,sources,refs,figures}.md,
check_sources.py, build_docx.py. Last check: files=11 tags=1132 OK=1072 MISSING_PATH=42 MISSING_KEY=2 PARTIAL=16.

## To do (in order)
1. Length: body is ~42.3k words (~110-120 pages) vs target 60-70 pages for the AI part — OWNER DECISION PENDING (trim all chapters to ~60 %,
   or trim only ch4a/ch4b by moving detailed tables to appendices, or keep). Do not cut negative results.
2. Fix the 42 MISSING_PATH / 2 MISSING_KEY / 16 PARTIAL from `python check_sources.py`.
3. Charts: one script + CSV + PNG (<=300 KB) per figure listed in frag/*_figures.md (pipeline architecture by code; c2k false/h; phone runtime;
   amendment timeline; CARLA closed-loop; fps/thermal ladders; the 17/11 data figures). fig_e1_corridor, fig_v12_nuscenes, fig_train_object have
   no data file (only 17/11 text values) — say so in the caption or keep a placeholder.
4. Write ch1_introduction.md, ch6_conclusion.md, front_matter.md (placeholders {{TEN_NHOM}} {{THANH_VIEN}} {{GVHD}}), 00_changes_since_1117.md
   (from `<!--changed:` comments), merge frag/* into glossary.md, placeholders.md, sources.md (sha256), references.md (IEEE, renumber).
5. `python check_sources.py` must exit 0; `python build_docx.py` -> FA26AI71_Thesis_AI_draft.docx (template = 17/11 docx on Desktop/TASK 3).
6. Later, when A75 numbers exist: fill {{A73_*}}/{{BENCH_*}} (scripts in E:/wt_app_test/scripts/ext75, scripts/phone/compare_score.py), then professor review.

## Source disagreements already found (keep both values in text)
LaneATT 75.09 vs 75.13; pool 6,920 vs 6,064; PC fps 48 vs 29.2; ladder v27 vs v28 (mirrored app logic); folds = 23 (33 unsupported); B2 quantisation
claim PARTIAL (u16 act / u8 per-channel weights); CARLA v2.1 R30 = post-hoc on the same Town13 FA clips (holdout 0.234/10 min); D1 TTC 0.185 s vs key_numbers +0.070 s (different pairs).
