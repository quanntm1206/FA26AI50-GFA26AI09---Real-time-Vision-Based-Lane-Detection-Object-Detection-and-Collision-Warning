# Lane RV3 status (2026-10-03, CARLA diagnostic only — not a real-vehicle safety system)

| Goal | Result | Evidence (under `$QUAN_LANE_ARTIFACTS`) |
|---|---|---|
| H1 package RV2 into repo | GO — Town13x marking/crossing + BDD C14 reproduce exactly | `dx_rv3_h1_reproduce_20261003/decision_h1_v1.json` |
| H2 end-to-end latency (gate p95 ≤ 66 ms) | GO — p95 53.35 ms (reference 80.5 ms), identical outputs | `dy_rv3_h2_latency_20261003/decision_h2_v1.json` |
| H3 real-image marking (gate acc ≥ 0.95, cov ≥ 0.90, locked BDD test) | NO-GO by 0.004 — C16 acc 0.946, cov 0.979 (C14 0.920) | `dz_rv3_h3_bdd_20261003/decision_h3_v1.json` |
| H4 mixed / BrokenBroken / tight curves | NO-GO — not verifiable in CARLA 0.9.16: OpenDRIVE worlds have no paint; Town06 curve routes have no road mesh (Road fraction 0.00) | `ec_rv3_h4_town06_20261003/decision_h4_v1.json` |

Code: `src/adas_baselines/lane/rv2` (vendored), `src/adas_baselines/lane/rv3` (fast marking, BDD range sampler, C15/C16/C17).
Lesson for future unseen captures: gate route choice on a semantic Road-fraction probe, not on OpenDRIVE topology alone.
