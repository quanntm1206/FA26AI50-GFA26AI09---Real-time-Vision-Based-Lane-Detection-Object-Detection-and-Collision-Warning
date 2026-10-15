# ADAS demo version 1 (2026-10-14) — research prototype, NOT a safety system

Recorded with the latest builds: phone app `feature/adas-proto-android` c12685c (proto 0.5.1: int8 YOLOv8s-A73 320, CLRNet lanes,
vehicle-type heads on the lead, thermal guard), PC backend `feature/adas-prototype-v1` (Khang runtime v22_pkg10, hybrid_img lead + LeadHold,
safe-gap rule vn_tt38_2024_art11). Device: Samsung Galaxy A73 (SM-A736B); PC: RTX 5060 Ti. Clip: A73 dash-cam recording
`a73_084053_t210_180s.mp4` (3 min, Vietnamese expressway) with its GPS CSV.

## D1 — PC live app, phone as camera (real A73 streams the clip + GPS over USB)
| File | What |
| --- | --- |
| `D1_pc_live_phone_stream/d1_pc_overlay.mp4` | PC overlay video (lanes, boxes, lead range, state) |
| `D1_pc_live_phone_stream/d1_phone_screen_streaming.mp4` | phone screen while streaming |
| `D1_pc_live_phone_stream/dashboard_*.jpg` | browser dashboard: TOO_CLOSE, SAFE, 60 s gap/latency charts |
| `D1_pc_live_phone_stream/d1_summary.json`, `d1_metrics.jsonl` | 3,702 frames in 176 s = **21.0 fps**, e2e latency p50 89 / p95 120 ms, speed 56-74 km/h from GPS |

## D2 — on-device ADAS on the phone (video replay of the same clip)
| File | What |
| --- | --- |
| `D2_phone_video_replay/d2_phone_screen_replay.mp4` | phone screen recording, full 3-min clip |
| `D2_phone_video_replay/d2_t{30..150}s.png` | screenshots every 30 s |
| `D2_phone_video_replay/d2_summary.json`, `run_*/` | 460 frames in 176 s = **2.6 fps** (thermal cap 3 fps, status MODERATE after earlier benchmarks), detector p50 82 ms, CLRNet lane p50 519 ms, vehicle-type labels on the lead (low / tall / work_van) |

## D3 — CARLA (Town04, 0.9.16)
| File | What |
| --- | --- |
| `D3_carla_live/live_ep5_overlay.mp4`, `dashboard_*.jpg` | live CARLA → PC backend, 120 s episode |
| `D3_carla_live/live_ep5_summary.json` | 1,161 frames: state agreement with ground truth **0.872**, speed error p50 0.27 km/h, lead range AbsRel p50 **0.046**, lead coverage 0.856 |
| `D3_carla_render_v6/<episode>/demo.mp4` + stills | offline renders with a ground-truth panel on the new capture v6 (8 lead vehicle models) |

Honest limits shown by the v6 renders (state agreement per lead model): Mini Cooper 0.93, Jeep Wrangler 0.87, Audi TT 0.82, VW T2 0.47,
CarlaCola truck 0.46, Mercedes Sprinter 0.39, Nissan Patrol 0.16; Lincoln MKZ (wet, gap ×1.6) never selected as lead. Tall vehicles and
far leads at 70 km/h are the weak cases (consistent with validation v2).

## Validation behind these demos
`E:/FA26AI71_Quan/artifacts/validation_v1/report/summary.md`, `E:/FA26AI71_Quan/artifacts/validation_v2/summary.md`
(lane CULane test F1 0.79, object mAP, KITTI LiDAR range checks, phone↔PC parity).

## D4 — lane marking type + lane change / crossing (added 2026-10-15)
See `D4_lane_events/README.md`: PC live demos (broken-line lane changes, solid-line violations) and on-device phone replays.
