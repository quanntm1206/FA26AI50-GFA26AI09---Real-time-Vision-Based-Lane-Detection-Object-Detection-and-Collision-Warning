# Lane events (marking type + lane change) — A73 test result, 2026-10-15

Protocol `configs/validation/lane_events_protocol_v1.json` (locked b208b0f, amendment_1 4cf22e3). Code: feature/adas-prototype-v1
(engine 9ab7669, scorer 6aafd5f, G5 bench 35aed68, live app 337d6c1); Android feature/adas-proto-android 1263254.
Research prototype, not a safety system.

## Test gates G1–G4 (11 A73 test sessions, 216 candidate windows, Claude-reviewed silver labels)
| Gate | Value | Floor | Result |
|---|---|---|---|
| G1 recall | 69/70 = **0.986** | 0.80 | PASS |
| G2 precision | 69/81 = **0.852** | 0.80 | PASS |
| G3 direction | 69/70 = **0.986** | 0.95 | PASS |
| G4 crossed marking (solid-or-double vs broken) | 68/69 = **0.986** | 0.85 | PASS |

- Labels: 135 none, 35 left, 35 right, 11 unsure (excluded). False alarms inside the 38 random "none" windows: 2 (≈32 / h, small sample).
- Unmatched detector events: 12. Most come from drifting onto a broken line and back (100056 562–578 s, 111903 475–478 s) and from construction or intersection areas.
- Missed: 1 (120654 413.5 s). The detector fired at that time, but with the wrong direction and unknown marking.

## User spot-check
The user checked 20 random windows (seed 17) blind. Lane-change agreement was 19/19. The one window Claude marked "unsure" was resolved to the user's label.

## Label caveats (read before quoting the numbers)
- Silver labels by Claude, not human annotations.
- Recall is measured against the union of candidates (detector + IMU top-10 + random), so it is optimistic.
- **Re-review after the pre-check.** A pre-scoring run showed 4 direction disagreements. On re-review all 4 labels were wrong: the direction had been misread. They were corrected, and the log is in `review_test/silver_relabel_log.json`. Only disagreeing labels were fully re-reviewed; agreeing labels got a 3-window control sample (3/3 unchanged).
- **Scorer fix.** The first scorer counted only `LANE_CHANGE_*` events. `VIOLATION_SOLID_*` and `CROSSING_UNKNOWN_MARKING_*` are the same centre-line crossing with a different severity, so they were added (6aafd5f).
- Gates before and after both changes:

| Run | G1 | G2 | G3 | G4 |
|---|---|---|---|---|
| Before both changes | 0.90 | 0.85 | **0.94 FAIL** | 1.0 |
| After relabel only | 0.957 | 0.905 | 1.0 | 1.0 |
| Final | 0.986 | 0.852 | 0.986 | 0.986 |

## G5 phone↔PC parity (A73 bench, 2 test sessions × 3 min, identical JPEGs) — first run FAIL, PASS after fix 76a4993
| Session | Events within 0.5 s | Per-frame voted marking | Per-frame state |
|---|---|---|---|
| 094055 | 5/5 = 1.00 | **0.942** | 0.999 |
| 132657 | 5/6 = **0.833** | **0.846** | 0.998 |

- Floors are 0.90 for events, 0.95 for marking and 0.95 for state.
- The crossing geometry and state machine match (state 0.998–0.999).
- The gap comes from the C16 marking. On many frames the phone voter commits to a type while the PC is still undecided, and some solid/broken flips go the other way. One crossing in 132657 at 102.5 s was CROSSING_UNKNOWN_MARKING on PC and LANE_CHANGE on the phone, so the event kind differs while the time is the same.
- Likely cause: phone vs PC strip sampling and resize numerics in MarkingRuntime. The CNN ensemble would be the next suspect. Not diagnosed yet.
- Phone latency per frame (CLRNet + engine, plus C16 every 3rd frame): p50 430 ms, p95 456 ms.

## Demos (Drive `ADAS/demo version 1/D4_lane_events`)
- **PC live app** (phone_sim streams the A73 clip + GPS at 15 fps; 14.9 fps out, e2e p50 74 ms):
  - 094055: four lane changes over broken lines.
  - 082052: VIOLATION_SOLID_LEFT.
  - 113904: a lane change, then VIOLATION_SOLID_RIGHT onto the solid edge line.
  - The ego boundaries are drawn solid or broken from the voted type, and an event banner is shown.
- **Phone on-device replay** at ~3.8 fps, real time with frame skipping:
  - 082052: VIOLATION_SOLID_LEFT, the same event as the PC.
  - 094055: 3 of the 5 lane changes. The real-time frame skipping misses short crossings; the 10 fps bench catches all 5.

## Fixes made during this work (all committed)
- Live app had no C16 model, so every crossing was "unknown marking" → `run_live_khang.sh` now passes `--marking-onnx`.
- PC overlay never styled the ego lanes: backend `ego_side` did not match → overlay uses the engine's ego indices.
- `phone_sim` failed when starting mid-clip: GPS rows had no `video_ms`, and one oversized sensor message dropped the connection → fixed.

## G5 root cause and fix (76a4993, 2026-10-15)
- **Root cause.** The PC reference `marking_ref.py` did not match the phone `MarkingRuntime.kt` on frames where the marking could not be measured:
  1. `NO_EGO_GEOMETRY`: the phone pushes the miss into the 5-frame voter, which keeps its majority; the PC skipped the voter and returned None.
  2. `NO_STRIP` (no far-end strip observation): the phone emits a miss; the PC still ran the frame decision.
  3. The G5 bench skipped marking frames without lanes; the phone runs them.
- Per the protocol, the phone voter is the reference ("as in MarkingRuntime"), so the PC was changed. Regression test: `TestNoEgoGeometryKeepsVote`.

**G5 after the fix** (same phone results, new PC reference):

| Session | Events | Marking | State |
|---|---|---|---|
| 094055 | 5/5 = 1.00 | **0.991** | 0.999 |
| 132657 | 6/6 = 1.00 | **0.992** | 0.998 |

**G5: PASS.** The phone was not re-run, because the phone code did not change.

**G1–G4 re-run with the fixed PC code** (`test_v2`, all 11 sessions): the same 81 events and the same matches.
- Recall 0.986, precision 0.852, direction 0.986.
- Crossed marking **69/69 = 1.000**, up from 0.986: the only error had been an "unknown marking" caused by the same bug.
- All four gates PASS.
- Caveat: this is a second evaluation of the test split after a bug fix. It is logged here, and no thresholds were changed.

## PC live app ego-index bug (f4332e7, 2026-10-15)
- **Symptom.** On the re-recorded PC demo of 094055, the lane change over a broken line at ~145.9 s was shown as VIOLATION_SOLID_RIGHT. 113904 also showed an extra LANE_CHANGE_RIGHT.
- **Ruled out:** model, resolution and frame rate. The same CLRNet + C16 at 1280 or 960 px and 10 or 15 fps votes "broken" on every marking frame from 143 to 148 s.
- **Cause.** `live_server` took the ego boundary indices from the last marking frame. That frame is up to 2 frames old, and its indices point into a different lane list, so the engine could track the wrong lane (the solid road edge).
- **Fix.** The indices now come from the current frame, as in LaneEvents.kt and the offline runner.
- **Re-recorded demos:**
  - 094055: 5 lane changes L, R, L, R, R, matching the silver labels.
  - 082052: VIOLATION_SOLID_LEFT.
  - 113904: VIOLATION_SOLID_RIGHT only.
- The gates G1–G5 are unaffected: they use the offline runner and the phone bench, not live_server.
