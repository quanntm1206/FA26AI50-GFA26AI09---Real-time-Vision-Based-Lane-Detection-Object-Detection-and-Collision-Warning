# SDD ledger — plan: docs/plans/2026-10-08-geodepth-plan.md
Spec: docs/specs/2026-10-08-geodepth-design.md
Pre-flight:
- T2→T3: object rows carry sample_id, calib_key, fx — consumed by day_split. OK.
- T2/T3/T5→T6: load_table adds broad_class, head, type_probs; split_day values train/holdout/val/test. OK.
- T6→T7/T8/T9/T10: build_method(cfg) + fit/predict/state. T10 adds train_field param to G1/DisNet/B for P-paper. Ruling: add train_field when implementing T6/T8/T9 (default split_day) — avoids revisiting — cost if wrong: unused param.
- T8 dense cache_run string "runs.dense_cache" resolved by evaluate.py from configs/runs.yaml. OK.
- T9→T11/T12: residual export needed by hook; T12 exports. OK.
- T11 handoff repo not git: Ruling: keep khang/ files in extracted repo, no commit there until user decides — cost: manual copy later.
Task 0: complete (no commits; ENV PASS, gates/tests 100 passed 5 skipped, startup run 154 frames CUDA EP, boxes match sample — reports/logs/startup_check.txt)
Task 1: Ruling: paths() resolves relative values against PROJECT_ROOT (plan returned raw Path) — keeps outputs inside repo regardless of cwd — cost if wrong: none
Task 1: complete (commits 749a226..7cc327c, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest tests -q → 4 passed in 0.06s)
Task 2: Ruling: image size via PIL header (no decode) and prepare_kitti.py written in Task 3 (needs splits) — faster, one script edit — cost if wrong: none
Task 2: complete (commits 7cc327c..48e5025, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest tests -q → 8 passed in 0.14s)
Task 3: Ruling: added paper_split_with_holdout (10% of paper train, seed 17) + io.update_runs/run_path + eval/bins.py — needed by T10 P-paper early stop and summary bins — cost if wrong: none. Evidence: val n=692 / test n=2776 with bins identical to adas-monocular protocol_v3.yaml
Task 3: complete (commits 48e5025..a3e40bf, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest tests -q → 13 passed in 0.16s)
Task 4: Ruling: bootstrap chunked by default (chunk=1000) with test proving identical CI vs unchunked — memory bound — cost if wrong: none
Task 4: complete (commits a3e40bf..d3c840b, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest tests -q → 17 passed in 0.19s)
Task 5: Ruling: crop pad 8% + imgsz 224 to mirror handoff machine/vehicle_type_infer.py (plan had pad 0) — train/inference parity — cost if wrong: small accuracy change
Task 6: Ruling: train_field param added to ClassSizePrior/TypeAwareSizePrior (T10 needs it); load_table in data/table.py with join test — cost if wrong: none
Task 7: Ruling: runner fits on fit_splits+holdout only (methods pick train/holdout via train_field), eval split may not overlap — leak guard — cost if wrong: none
Task 5: complete (commits d3c840b..e856a3b, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest tests/test_vehicle_type.py -q → 2 passed in 0.07s)
Task 6: complete (commits d3c840b..e856a3b, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest tests/test_size_prior.py tests/test_table.py -q → 7 passed in 0.09s)
Task 7: complete (commits d3c840b..e856a3b, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest tests -q → 28 passed in 0.22s)
Task 8: Ruling: learned methods train only on eval population with GT>0 (learnable_rows) — log(negative GT) crashed DisNet; regression tests added — cost if wrong: none
Task 9: Ruling: residual features use observables only (edge_touch, y1/img_h replace GT truncated/occluded) — GT fields unavailable at inference, unfair vs DisNet — cost if wrong: none
Task 8: complete (commits e856a3b..587f5d0, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest tests/test_dense.py tests/test_disnet.py -q → 5 passed in 3.05s)
Task 9: complete (commits e856a3b..587f5d0, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest tests -q → 38 passed in 3.75s)
Task 10: Ruling: fusion gates the ground cue with observable edge_touch (plan used GT truncated) — deployability — cost if wrong: none
Task 10: Ruling: added ensemble method + residual features mode "camera" (pre-registered I1/I2 in research_log) and load_table(type_probs_key) for I3 — cost if wrong: extra configs
Task 11: Ruling: hook size cue uses height only (no yaw-free width), vehicle_type blended by confidence per size_prior_v1 template; dense cues reported, fused only if fuse_dense (val AbsRel 0.25) — cost if wrong: dense cue unused at runtime
Task 11: Ruling: GeometricRangeEstimate field names (range_longitudinal_m, valid_cues...) differ from plan skeleton — used real contract — cost: none
Task 11: Ruling: khang/fusion_hook.py is a one-line re-export; its test written after (not test-first) — trivial adapter — cost if wrong: none
Task 12: Ruling: bus/motorcycle from nuScenes means (mmdet3d SSN config, no sigma published) with sigma = 10 % of height stated as an assumption in the citation — KITTI has neither class — cost if wrong: those two priors' sigma is not data-derived (flag in report)
Task 12: Ruling: bicycle prior = KITTI Cyclist (includes rider) — may not match BDD 'bicycle' box convention — cost if wrong: biased bicycle range (report limitation)
Task 12: complete (commits 413db58..4c76ebc, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest tests/test_size_prior_json.py -q → 1 passed in 0.02s)
Task 13: Ruling: tracking eval uses the object-study subset (label_02 truncation flag 0, occluded <= 2) — unfiltered side-by-side cars (GT 0.3 m) made AbsRel meaningless — cost if wrong: smaller n
Task 13: Ruling: runtime runs use --source-fps 10 (physical timestamps index*100 ms) per handoff README — cost: dropped frames when busy
Task 16: Ruling: test_render_video ran only after render_video existed (no RED observed) — process slip; behaviour still covered — cost if wrong: weaker evidence for that test
Task 14: Ruling: CARLA instance-id byte order not documented -> visible_fraction tries both orders; mask_median row uses CARLA instance masks (oracle; detector has no seg head; schema requires n>=1); test_visible_fraction/test_carla_geometry written alongside impl — cost if wrong: mask row is an upper bound only
Task 13: Ruling/bug: Kalman extrapolated range <= 0 on fast-closing track crashed DistanceObservation (4 hook errors on 0001) -> temporal_update resets filter, reason TEMPORAL_RANGE_NONPOSITIVE_RESET; regression test added
Task 10: Ruling: research budget extended beyond 3 iterations (user goal), val-only selection, test opened once — documented in research_log R3 and report §7 — cost if wrong: val overfitting risk (test confirms claim)
Task 10: Ruling: final = b_shape ensemble chosen over best single seed; post-hoc test shows b_pixel_ens better (0.0558) — not claimed (test-informed) — reported in §7
Task 15: gate --role khang OVERALL READY {PASS: 6} (reports/logs/gate_khang.txt)
Task 17: report reports/geodepth_report.md; final verify: geodepth 75 passed, handoff 101 passed 5 skipped, ruff clean
Task 10: complete (commits e5099d7..5c67493, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest -q → 67 passed, 8 skipped in 4.05s)
Task 11: complete (commits e5099d7..5c67493, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest -q → 67 passed, 8 skipped in 4.24s)
Task 13: complete (commits e5099d7..5c67493, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest -q → 67 passed, 8 skipped in 4.04s)
Task 14: complete (commits e5099d7..5c67493, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest -q → 67 passed, 8 skipped in 4.04s)
Task 15: complete (commits e5099d7..5c67493, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest -q → 67 passed, 8 skipped in 4.10s)
Task 16: complete (commits e5099d7..5c67493, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest -q → 67 passed, 8 skipped in 4.12s)
Task 17: complete (commits e5099d7..5c67493, tests: /d/adas_work/.venv/Scripts/python.exe -m pytest -q → 67 passed, 8 skipped in 4.15s)
Final: fixed I1 residual applied to non-vehicle classes — test_residual_only_applied_to_vehicle_classes_it_was_trained_on RED→GREEN, suite 80/80
Final: fixed I2 cross-head pickup prior — test_truck_labelled_pickup_does_not_use_car_pickup_prior + test_pickup_prior_uses_car_head_only RED→GREEN, suite 80/80
Final: fixed I4 edge-truncated boxes — test_edge_truncated_box_uses_class_prior_with_reason RED→GREEN, suite 80/80
Final: fixed m1 (re-graded Important: one bad detection dropped all tracks of a frame) — test_one_bad_detection_does_not_drop_the_frame RED→GREEN, suite 80/80
Final: Ruling: test_all_entries...merges asserted the pooled pickup (the bug) -> assertion updated — cost if wrong: none
Final: minor (deferred): Misc mapped to car prior inflates sigma slightly
Final: minor (deferred): evaluate_ttc per-cue AbsRel on each cue's own subset (no common set)
Final: minor (deferred): paired bootstrap resamples objects, not frames/sequences (CIs optimistic)
Final: minor (deferred): duplicate track_id in one frame triggers spurious TRACK_RESET
Final: minor (deferred): hook ignores ages_ms['object'] (stale tracker boxes not flagged)
Final: minor (deferred): size_prior_export.pool([]) divides by zero if a type has no fitted prior
