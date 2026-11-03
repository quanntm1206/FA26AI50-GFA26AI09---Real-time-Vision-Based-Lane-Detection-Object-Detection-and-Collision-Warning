# D4 — lane marking type + lane change / crossing (2026-10-15). Research prototype, not a safety system.

**Ego lane boundaries** are drawn by their voted marking type:
- solid = thick solid line
- broken = dashed
- unknown = grey dashed

**Events:**
- LANE_CHANGE_LEFT/RIGHT: the car crossed a broken line.
- VIOLATION_SOLID_LEFT/RIGHT: the car crossed a solid line.
- CROSSING_UNKNOWN_MARKING_*: the car crossed a line whose type is unknown.

**States:** CENTERED, NEAR_*, CROSSING_*.

| Folder | What |
|---|---|
| `pc/pc_094055_lanechange_160s` | PC live app after fixes 76a4993 + f4332e7 (A73 clip + GPS streamed at 15 fps): 5 lane changes L, R, L, R, R over broken lines, matching the silver labels; overlay.mp4 + still_*.jpg + metrics.jsonl |
| `pc/pc_082052_solid_left_50s` | Crossing a solid line → VIOLATION_SOLID_LEFT (after fix) |
| `pc/pc_113904_solid_right_35s` | onto the solid edge line → VIOLATION_SOLID_RIGHT (one event, same as the offline run) |
| `pc/_before_fix_76a4993/`, `pc/_superseded_76a4993_only/` | earlier recordings kept for comparison. The second set still has the live ego-index bug fixed in f4332e7 (a false VIOLATION_SOLID_RIGHT on 094055 ~145.9 s and an extra lane change on 113904). |
| `phone/solid_082052` | On-device replay on the A73: screen recording, screenshots every 4 s, run log. Shows VIOLATION_SOLID_LEFT. The phone code did not change with the fix. |
| `phone/lanechange_094055` | On-device replay, 160 s: 3 of 5 lane changes. Real time at ~4 fps skips short crossings; the 10 fps bench catches all 5. |
| `charts/` | `gates_g1_g4.png`, `g5_parity_before_after.png`, `per_session_counts.png` + `make_charts.py` + the JSON data it reads |

**Test result** (11 A73 sessions, Claude-reviewed silver labels, user spot-check 19/19, final run test_v2 after fix 76a4993):
- Recall 0.986, precision 0.852, direction 0.986, solid/broken of the crossed line 1.000.
- Phone↔PC parity G5: PASS after the fix (marking 0.991/0.992, events 1.00, state 0.998). Before the fix, the PC voter dropped to "unknown" on frames without ego lanes (marking 0.942/0.846, FAIL).

Details: `E:/FA26AI71_Quan/artifacts/validation_v3/lane_events/summary.md`.

