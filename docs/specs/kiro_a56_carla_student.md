# Kiro spec — amendment 56 step 1: run the deployed lane student (a13d2 fp32 onnx) on the CARLA capture

Read `docs/reports/app/app_fps_protocol_v1.json` -> `amendment_56` and `amendment_54` first. Do not commit.

## Change
Extend `scripts/carla/carla_lanes_clrnet.py` with `--model {clrnet,student}` (default clrnet, existing behaviour byte-identical)
and `--student-onnx` (default `D:/FA26AI71_lane_student/a13_d2_export/ufldv2s800_student_a13d2.onnx`). For `student`, reuse the
app-mirror preprocessing + decode already in `scripts/phone/lane_replay.py` (AdasPipeline.runLaneModel / QnnLaneRuntime mirror:
cv2 INTER_LINEAR, BGR/255, NCHW, ORT CPU, `decode_ufldv2`, 4 slots) — import its functions, do not copy them. Use the same
CARLA crop choice as the clrnet path (documented deviation, whole frame band), map points back to 1280x720, write the same
lanes.csv / metrics.csv / summary.json format. The 4 student slots go to lanes.csv in slot order; empty slots omitted.
Add tests in `tests/carla/test_carla_lanes_clrnet.py` for the student path on a synthetic logits array (decode -> lanes.csv
row) and keep all existing tests green.

## Run (after tests pass; write outputs only to E:, D: is nearly full)
1. Smoke: 2 episodes as in amendment 54 (`E:/week_runs/a54/smoke_eps.txt`) with `--overlay 10` -> `E:/week_runs/a56/smoke`,
   report ego-pair fraction and look at 2 overlays.
2. Full: `--episodes E:/week_runs/a54/episodes.txt --out E:/week_runs/a56/lanes --overlay 40`, then
   `scripts/phone/geo_hold_lanes_replay.py --runs E:/week_runs/a53v2b/cam_in --lanes E:/week_runs/a56/lanes --out
   E:/week_runs/a56/lead_cam_in --w 1280 --h 720 --cx 640 --cy 326.5 --cam-h 1.5`.
Reply with diff summary, pytest counts, smoke numbers, full-run summary.json scenario fractions, lead_summary totals.
