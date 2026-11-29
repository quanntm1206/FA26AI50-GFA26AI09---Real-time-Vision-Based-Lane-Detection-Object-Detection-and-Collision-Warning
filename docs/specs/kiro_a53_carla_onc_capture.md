# Kiro spec — amendment 53 step 3: CARLA oncoming / VN-mix capture with camera + radar + full actor GT

Create in E:\wt_app_test: `scripts/carla/carla_onc_capture.py`, `scripts/carla/onc_gt.py` (pure functions),
`configs/carla/carla_onc_protocol_v1.json`, `tests/carla/test_onc_gt.py`. Do not modify other files. Do not commit.

## Read first (reuse patterns, do not import across repos)
- `E:\wt_cursor_safegap\scripts\risk\carla_fcw_capture.py` (3088 lines): synchronous-mode setup, camera / collision sensor wiring,
  frame writing, frames.jsonl, episode loop, cleanup, the spawn-filter bug near carla_fa_capture.py L314 (avoid it).
- `E:\FA26AI71_Quan\carla_captures\capture_fa_v1\camera.json` (camera 1280x720, fx 640, height 1.5 m, pitch 3 deg) — keep identical.
- `E:\week_runs\carla\radar_sign_test.py` (working radar attach; velocity < 0 = approaching).
Run with Windows Python 3.12 and `PYTHONPATH=E:/FA26AI71_Quan/envs/carla_eval_py312`; the CARLA server is already running on
localhost:2000 (CARLA 0.9.16). Synchronous mode, fixed_delta_seconds 0.1, seeds from the protocol.

## Sensors (attached to ego)
- RGB camera as legacy (JPEG quality 92) -> `frames/<ep>/%06d.jpg`.
- `sensor.other.radar`: x=2.3, z=1.0, horizontal_fov 35, vertical_fov 10, range 100, other attributes default; per tick write all
  detections `[velocity, depth, azimuth, altitude]` -> `radar/<ep>.jsonl` (one line per tick: `{"t_s", "points": [[v,d,az,alt],...]}`).
- collision sensor -> episode `collision` (actor id, t).
- `camera.json`, `radar.json` (all attribute values as strings) written once per capture.

## Ground truth per tick -> `actors/<ep>.jsonl`
Ego and every vehicle / two-wheeler / walker within 100 m: `id, type_id, base_type (car/truck/motorcycle/bicycle/walker), x, y, yaw_deg,
vx, vy, extent_x, extent_y` (world frame, bounding-box extents), plus ego `speed_mps`. `frames.jsonl`: one row per tick `{episode,
frame_file, t_s, scenario, weather, ego_speed_mps, params...}`.

## onc_gt.py (pure, unit-tested; used later by the scorer)
- `footprint(x, y, yaw_deg, ex, ey) -> 4x2 corners`; `overlap(poly_a, poly_b) -> bool` (SAT on rectangles).
- `threat_at(ego, other, horizon_s=3.0, dt=0.1) -> (bool, t_first_overlap or None)`: constant-velocity extrapolation of both
  footprints, overlap within horizon.
- `ttc_geom(ego, other)`: first overlap time (inf if none) within 10 s.

## Scenarios (protocol json lists the grid; ego driven by a simple lane-following controller: target speed, steer from the next
waypoint, NO autopilot except VN_MIX; the other actor follows its own waypoint path with `set_target_velocity` each tick so the radar
sees true velocities)
- `ONC_PASS` (Town01, Town02): straight two-way segment; oncoming actor in the opposite lane, starts 80 m ahead, lateral gap from the
  ego lane edge in {1.5, 2.5} m (lane offset of its path), speeds ego {20, 40} km/h x other {20, 40} km/h.
- `ONC_NARROW` (Town07 narrow road): same with gap {0.6, 1.0} m.
- `CCFhos` (Town01/Town02): oncoming starts in its lane and drifts linearly into the ego lane centre over 2.0 s, starting when
  geometric TTC = 4 s; ego does not brake; episode ends at collision or 25 s.
- `CCFtap` (Town10HD or Town01 junction): oncoming vehicle turns left across the ego path at a junction (use the junction waypoint
  graph to pick the left-turn lane); timing so that the paths cross when ego arrives; speeds ego {20, 30} km/h, other {10, 20} km/h.
- Vehicle types for the other actor: one car, one truck, one motorcycle (choose blueprints with `base_type` / `number_of_wheels` == 2
  at runtime; list the chosen ids in the protocol output).
- Weather {ClearNoon, CloudySunset}. Episodes 15-25 s. Target total ~120 episodes (trim the grid evenly if needed, write the final list).
- `VN_MIX` (Town01, Town10HD): Traffic Manager, ego on autopilot at 30-45 km/h, 80 NPCs of which >= 40 % two-wheelers,
  `vehicle_lane_offset` random in [-0.6, 0.6] m for two-wheelers, `random_left/right_lanechange_percentage` 10, ignore lights 5 %,
  distance_to_leading_vehicle 2 m; 6 drives x 10 min (total 60 min), seeds fixed.

## CLI
`python scripts/carla/carla_onc_capture.py --protocol configs/carla/carla_onc_protocol_v1.json --out E:/carla_onc/capture_onc_v1
[--only SCENARIO] [--limit N]`. Resume: skip episodes whose `<ep>/DONE` exists. Log per episode: frames, collision, wall time.

## Tests (pytest, no CARLA needed)
`tests/carla/test_onc_gt.py`: overlap true/false cases; head-on approach -> threat with correct first-overlap time; parallel
passing at 2 m gap -> no threat; crossing path timing.

## Smoke (with the running server)
Run `--only ONC_PASS --limit 1` and `--only CCFtap --limit 1` and `--only VN_MIX --limit 1` (VN_MIX with 60 s) and report:
frames written, radar points per tick (median), actors per tick, whether the oncoming / turning actor appears in the camera, and
whether a collision was recorded for CCFhos `--limit 1`. Reply with the diff summary, pytest output and the smoke numbers.
