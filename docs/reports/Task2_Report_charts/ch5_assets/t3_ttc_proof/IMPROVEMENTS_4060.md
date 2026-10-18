# Improvement backlog (post-AFK)

Prioritized for follow-up sessions. Evidence from this AFK run.

## P0 — correctness / report integrity
1. **CCD lead_time**: median ~358s; `accident_s_approx = start_frame/fps` likely wrong vs clip-local time. Fix before citing CCD pilot.
2. **Ped test n=16 vs protocol 14**: confirm which 2 are excluded (or update protocol note). Document exact episode list.
3. **Test-once mixing highway+ped**: protocol lists them separately; publish per-split tables (already have per_episode_*.json — aggregate).
4. **A0 “avoid” 0.48**: verify pass1 oracle semantics vs analytic no-brake; disclose in §4.11.

## P1 — science / power
5. Power curve says n=34 underpowered (~0.47); we used n=50 — ok-ish, but report Holm + CI fully.
6. Wire **FA CI Clopper–Pearson** on real FA 2.05/10min into decision text.
7. Sensitivity: add weather/adverse cells if frames have `weather_adverse`.
8. C1: E3 AbsRel≈3.1 looks broken vs E4 — audit E3 estimator on capture_fcw_v2 before claiming metric-TTC.

## P2 — engineering
9. `find_stem` / runtime map: support `.jsonl.gz` preference when both exist; skip 0-byte files.
10. `phase_repro_gate`: auto-run A4 replay on pass1_highway_test (status still READY_BUT_NOT_AUTO_RUN).
11. Robocopy/Drive: never trust folder counts alone; keep verify script (nonzero bytes).
12. BoxMOT DeepOcSort +74 ms — document as latency DQO fail even if HOTA improved.

## P3 — process
13. Split experiment branches (done in this session): ttc / tracking-p2 / lily.
14. Commit markers RESULT/MANIFEST hashes into inputs_manifest after robocopy.
15. Lily: block quantitative baseline until human identity pointer.
