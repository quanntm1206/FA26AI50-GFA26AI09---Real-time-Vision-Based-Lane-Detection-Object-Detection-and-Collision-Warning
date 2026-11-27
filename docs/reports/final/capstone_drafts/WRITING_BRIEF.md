# Writing brief — FA26AI50 thesis, AI part (shared by every writer; read fully before writing)

## Target
English, academic but plain, short sentences. IEEE numeric citations `[n]` keyed to `references.md` (one shared list; add an entry only from
`E:/wt_app_test/Phân chia/Integration_Triet_Khang/REFERENCES.md`, the 17/11 report reference list, or a verified DOI/URL — never from memory).
Structure = Faculty 6-chapter thesis (Ch1 Introduction, Ch2 Background & Related Work, Ch3 Analysis & System Design / Proposed Method,
Ch4 Experiments & Results, Ch5 Implementation & Deployment (AI deployment only), Ch6 Conclusion & Future Work) + front matter + appendices.
Whole AI part ~60-70 pages (~22-26k words). Out of scope (owner decision 2026-11-26: AI part only, no software-engineering sections and no SE placeholders): UI/UX screens, streaming, RAG, CI/CD,
Docker/microservices, monitoring dashboards, load/stress testing, UAT/SUS. Do not write them and do not insert `{{SE_SECTION}}` lines.

## Base text
The 17/11 report text: `C:/Users/Admin/AppData/Local/Temp/claude/b86acb3c38c2483d/ff0ac2d6-deea-4819-b982-4f5c4fd208e3/scratchpad/report_1117.md`
(dump of `C:/Users/Admin/Desktop/TASK 3/Capstone_Report_FA26AI71.docx`). EXTEND and CORRECT it: reuse its correct text, rewrite into the
6-chapter structure, update every number that changed. Mark each changed number with an HTML comment right after it:
`<!--changed: 1117=<old value>; why=<amendment/stale_numbers>-->`. Known corrections: `E:/wt_app_test/docs/reports/final/stale_numbers.md`.

## Number rules (hard)
1. Every number carries `[src: <path>#<json.key.path or Lline or §section>]` immediately after it (or after the table, one tag per row if rows come from
   different files). Paths absolute (E:/..., G:/My Drive/..., C:/...). JSON key paths dotted (e.g. `amendment_70.result.file`).
2. Unknown -> `{{MISSING: <what>; looked: <paths>}}`. Never estimate, round differently from the source, or recompute unless you show the formula
   and both inputs with tags.
3. Pending A75 numbers -> `{{A73_<SYSTEM>_<METRIC>}}` / `{{BENCH_<MODEL>_<METRIC>}}` (SYSTEM in OURS, OP, FP, LYNE, VCA, SDI, LYNE_A, VCA_A, OADAS_A;
   METRIC e.g. FALSE_PER_H_PESS, FALSE_PER_H_OPT, FALSE_PER_H_EST, NUISANCE_PER_H, PPV_STRICT; BENCH e.g. BENCH_VCA_ORT_CPU_MS_P50).
   Producing scripts: E:/wt_app_test/scripts/ext75/score_all.py, scripts/ext75/bench_runtime.py, scripts/phone/compare_score.py,
   E:/week_runs/a75/phone_bench/bench_raw/*.json.
4. Negative results are results: state rule, gate, number, verdict FAIL. Never write "better", "robust", "safe", "state-of-the-art" unless a registered
   rule said PASS for exactly that claim.
5. Distinguish registered rule (method) from result (outcome). Pre-registered gate + result + verdict in tables.
6. Code facts cite `file:line` (e.g. `E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AppDefaults.kt:31`).
7. No GPS coordinates, no personal data, no dataset/A73 images (figures: only files under `C:/Users/Admin/Desktop/TASK 3/figs/qualitative/` and
   charts produced under capstone_drafts/charts/). Never read .env/credentials.
8. Do NOT run experiments, scorers, training, or open test/embargo sets. Read-only on everything except your own output files.

## Terms
Keep project names (S0, S9, S12, on40, v2m, ekf_h, geo_hold, D-d, F13, tier A / tier B, amendment N, LOSO, ABBA, IVBSS owner labels, E4, R30 ...).
Define each on first use in your chapter AND add it to your glossary fragment.

## Output contract per writer
Write ONLY your assigned files under `E:/wt_report_drafts/docs/reports/final/capstone_drafts/` plus three fragments named with your writer id:
`frag/<id>_glossary.md` (term | definition | first file), `frag/<id>_placeholders.md` (placeholder | what | producing script | expected file),
`frag/<id>_sources.md` (every file you cited, one per line), `frag/<id>_refs.md` (IEEE references you used, with origin), and
`frag/<id>_figures.md` (each figure/table you referenced: id, caption, data source file, whether a chart script is needed — chart scripts are written
by the chart writer, you only reference `charts/<name>.png`). Use heading levels: `#` chapter, `##` section, `###` subsection; tables in GitHub markdown
with a `Source:` line under each. Do not git commit (the orchestrator commits).

## CARLA closed-loop: how to report (decided by the orchestrator, evidence checked)
- v1 (Town04, Oct 16-17): rear-end <= 50 km/h avoided 18/22 (v2 scoring) and 15/22 under the conservative amendment-3 rescoring; gate FAIL
  (sources: E:/FA26AI71_Quan/artifacts/crash_eval_20261016/crash_summary_v2.json, score3_test_highway_b1.0.json, crash_stats_v1.json,
  nhtsa_timing_v1.json, deviations_v1.json).
- v2.1 (Town13 virtual proving ground, Oct 17-19): first scored run cv21c = 0/22 with oracle also 0 -> diagnosed as a capture defect (ego
  constant-velocity latch overwrote the brake command; fixed in commit 87ce7f4, pass-2 median decel 6.52 m/s^2) -> cv21d: 22/22 (CP lower 0.846),
  34/34 highway pass-2 avoided. FA Town13 1.41/10 min under the frozen rule E4; 0.938/10 min only after adding a 30 m range gate (R30) chosen on the
  same 20 Town13 FA episodes (a 10/10 tune/holdout split gives holdout 0.234/10 min) -> R30 is a post-hoc amendment candidate, NOT a pre-registered
  result; report both and say so. PED: not claimable (validity SET_TECH_FAIL, lead warnings ~absent). Sources:
  G:/My Drive/ADAS/results/crash_v21_20261019/summaries/{cv21c_summary.json,cv21d_summary.json}, .../mix/p1_fa_holdout_E4R30.json,
  E:/wt_cursor_safegap/docs/reports/crash_v21_gap_close_20261019/{README.md,numbers.json}, E:/FA26AI71_Quan/artifacts/crash_eval_20261016/crash_protocol_v2.json.
- The app-pipeline CARLA work in amendments 65 / 71 / 72 (imminent tier, NCAP-style audit, TTC ladder) is a separate line: report from the protocol.

## Main sources (map)
- App/warning record: E:/wt_app_test/docs/reports/app/app_fps_protocol_v1.json (amendments 1-75, stats_plan_v1, prototype_v2_alerts) and the
  21 narrative reports in E:/wt_app_test/docs/reports/app/*.md (research_framing_v1, final_kpi_v1, app_fps_v1, thermal_fps_v18, warn_rules_v19,
  range_ttc_v13, fcw_false_warning_v37, carla_radar_tradeoff_v53, s12_improve_v68, new_signals_v69, pc_phone_ladder_v27, phone_gap_attribution_v28 ...).
- App code: E:/wt_app_test/apps/android/app/src/proto/java/com/fa26ai71/adas/proto/ (AppDefaults.kt, AdasPipeline.kt, WarningEvents.kt,
  depth/TtcFilters.kt, S12Gate.kt, OsmRoadIndex.kt, LeadSelector*, AlertTiers.kt, AlertSounds.kt, TailgateTier.kt, ProtoActivity.kt).
- A75: E:/week_runs/a75/*_c2k_score.json, LYNE_PHONE_runtime.json, E:/week_runs/a74/runtime_74.json, F:/ext75/COMMITS.txt, C:/a75_sbs/README.md,
  scripts in E:/wt_app_test/scripts/ext75/ (docstrings).
- Demo: D:/FA26AI71_demo_v2/one120/README.md (cite only).
- Key numbers: E:/wt_app_test/docs/key_numbers.json, E:/wt_app_test/docs/ARTIFACTS.md.
- Task 2 report (Vietnamese, Oct 17): E:/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/docs/reports/Task2_Report_FA26AI71.docx
  (+ Task2_Report_charts/). Object/lane results also in the research vault E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas/{experiments,decisions,incidents}/.
- Research questions & threats: E:/wt_app_test/docs/reports/app/research_framing_v1.md.

## Paper-voice rule (2026-11-27)
No "What this chapter answers" box and no "> Findings." box. Each chapter opens with a paragraph that states its question and claim and closes with a paragraph that states what was shown (with its strength) and what was not. Abstract, Chapters 1, 2, 4.5 and 6 are written in paper voice; numbers never change by rewriting.
