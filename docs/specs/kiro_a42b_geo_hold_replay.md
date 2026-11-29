# Kiro spec — amendment 42b: Python mirror of lead=geo_hold (for PC tracks without lanes)

Create `scripts/phone/geo_hold_replay.py` and `tests/phone/test_geo_hold_replay.py`. Do not modify other files; do not commit.

## Read first (mirror EXACTLY, cite file:line in comments)
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/LeadSelector.kt` (133 lines): `GeoCorridor` (cx, horizonY, camH,
  halfWidthM 1.75, `lateralM`), `LeadSelector.select(tracks, ego, w, h, yHorizonFrac, geo, ext)`.
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/LeadHold.kt` (164 lines): `LeadHold.update(selected, tracks, tNs, ego,
  relationOf, ext)` and its constants.
- `apps/android/app/src/proto/java/com/fa26ai71/adas/proto/AdasPipeline.kt` ~lines 320-330 (`setLeadGeo`, how cx/cy default to frame
  centre / y_horizon) and 694-702 (geo_hold branch: relationOf = "ADJACENT" when |geo.lateralM(t)| > 1.5 * geo.halfWidthM).
- `scripts/phone/lead_ext_replay.py` (existing mirror of the lead=app path: `select`, `LeadHold`) — reuse its style; do not change it.
Use `ego = None` on every frame (no lane model on this path) and `ext = None` unless the Kotlin default for geo_hold sets one
(check `holdExt` / `leadExt` defaults in AdasPipeline for the default run config; mirror whatever the default is).

## CLI
`python scripts/phone/geo_hold_replay.py --runs DIR --out DIR --w 1164 --h 874 --cx 582 --cy 437 --cam-h 1.22`
For every run folder (tracks.csv, headless.json, run.json): group rows by video_ms in order, build the per-frame track list
(track_id, cls, conf, x1,y1,x2,y2, range_m), run select + LeadHold, write a copy of the run with `is_lead` rewritten (1 for the held
lead row of that frame, else 0); run.json run_config.lead = "geo_hold_replay". Rows and all other columns unchanged.

## Tests (synthetic, no real data)
- GeoCorridor.lateralM matches the Kotlin formula on 3 hand-computed points.
- select picks the in-corridor closest track; nothing in corridor -> none.
- hold keeps a lead that leaves the corridor briefly, releases it once |lateral| > 1.5 * 1.75 m (ADJACENT).
- CLI on a tiny tmp run: only is_lead changes.
Run `wsl /home/admin_mugen/adas_exp/.venv/bin/python -m pytest tests/phone/test_geo_hold_replay.py -q` (from /mnt/e/wt_app_test).

Reply with: the Kotlin lines you mirrored (file:line), the ext/holdExt default you found, the diff summary, pytest output.
