# Lane RV2 research code (vendored) — reproduce

Package `adas_baselines.lane.rv2` = frozen research modules vendored by `scripts/lane/vendor_rv2.py` (imports + path anchor only; `MANIFEST.json` has source/vendored SHA-256). Data/models stay in `QUAN_LANE_ARTIFACTS` (default `E:/FA26AI71_Quan/artifacts/lane/intrusion_next`).

Reproduce frozen results: `PYTHONPATH=src python scripts/lane/rv2_reproduce.py --out-dir <new dir>` → Town13x marking (C13), Town13x crossing (FT1r4), BDD100K val (C14) must report `ALL MATCH` (verified 2026-10-03: `intrusion_next/dx_rv3_h1_reproduce_20261003/reproduce_report.json`).

Decision packets: `dk/dn/dq/dt/du_goal_decision_*`, `dv_bdd_marking_20261003`. Simulator research only — not a real-vehicle safety system.
