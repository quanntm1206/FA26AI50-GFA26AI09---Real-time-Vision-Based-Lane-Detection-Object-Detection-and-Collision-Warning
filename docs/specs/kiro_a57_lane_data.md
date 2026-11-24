# Kiro spec — amendment 57 steps 2-3: CARLA auto lane labels + BDD100K yellow-centre-line labels

Read `docs/reports/app/app_fps_protocol_v1.json` -> `amendment_57` first. Do not commit. D: is read only (2.8 GB free); all
outputs under `E:/week_runs/a57/`. Do NOT touch `scripts/lane/finetune_student_a73.py` or anything another job uses
(an amendment 56b job is running: `E:/week_runs/a56b/` — read only).

Target label format = `scripts/lane/a73_pseudo_labels.py` v2 `labels.jsonl` rows + the 800x320 input JPEG it saves (same crop
convention: CULane 1640x590 coordinates of the app lane-input crop, 4 slots ego-left index 1, ego-right index 2, outer 0 / 3;
`ignore` / `ignore_below_y` fields allowed). Reuse its functions (`assign_slots`, crop / resize, writer) — import, do not copy.
Add `"source": "carla" | "bdd"` to each row.

## A. `scripts/carla/carla_lane_gt.py`
- CARLA 0.9.16 server on localhost:2000 (started; wait for it), Windows Python 3.12 with `PYTHONPATH=E:/FA26AI71_Quan/envs/carla_eval_py312`
  (as `scripts/carla/carla_onc_capture.py`). Load each map once (`client.load_world`), query `world.get_map()` only — no actors,
  no simulation ticks needed.
- Capture: `E:/carla_onc/capture_onc_v2` (frames/<ep>/%06d.jpg 10 Hz, actors/<ep>.jsonl with the ego pose per tick, episodes.jsonl
  with the map per episode, camera.json: 1280x720 fx=fy=640, height 1.5 m, pitch 3 deg down, at the ego origin — check the
  capture script for the exact camera transform and reuse it).
- Per sampled frame (1 Hz = every 10th tick): ego waypoint `map.get_waypoint(ego location, project_to_road=True,
  lane_type=Driving)`; walk `wp.next(1.0)` 5..60 m ahead (follow the branch closest to the ego heading at junctions; stop at a
  junction if ambiguous); left boundary = wp location - right_vector * lane_width/2, right = + right_vector * lane_width/2;
  keep a boundary point only if that side's `left_lane_marking.type` / `right_lane_marking.type` != NONE. Outer lanes: the
  same for `wp.get_left_lane()` / `get_right_lane()` (Driving only) -> slots 0 / 3. Project world points to the image with the
  exact camera extrinsics / intrinsics; drop points behind the camera or outside the image; a boundary with < 4 projected
  points is absent. Then image -> app lane-input crop -> CULane 1640x590 coords as the pseudo-label script does.
- Splits per amendment 57: `train` = Town01 episodes (ONC_PASS, CCFhos, VN_MIX Town01 drives); `heldout` = Town02 +
  Town10HD (written but flagged `heldout`, never used for training). Output `E:/week_runs/a57/carla_labels/{img/, labels.jsonl,
  summary.json}` (frames per split / scenario, boundary presence rates).
- Tests (`tests/carla/test_carla_lane_gt.py`, no server): projection of a synthetic straight lane at known pose -> expected
  pixel rows (pinhole math with the 3 deg pitch), marking NONE -> absent, < 4 points -> absent.
- QC: `--overlay 40` random train frames with the 4 slots drawn on the full frame -> `E:/week_runs/a57/carla_labels/overlay/`.

## B. `scripts/lane/bdd_lane_labels.py`
- BDD: `E:/Đồ án/data/canonical/BDD100K/annotations/bdd100k_labels_images_train.json` (old format) + `images/100k/train`.
- Reuse (import) the GT conversion of `E:/FA26AI71_Quan/lane_worktree/scripts/lane/phone_lane_bdd_eval.py` (category `lane/*`,
  `laneDirection == parallel`, drop crosswalk / road curb, edge-pair merge < 20 px, bezier sampling) — import by path, do
  not copy; if import is impossible, vendor ONLY the needed functions into the new script with a comment citing the source
  file and commit.
- Filter: images whose kept parallel lanes include `laneType` (or category) double yellow / single yellow (record the exact
  attribute values found), `timeofday` in {daytime, dawn/dusk}; sample 4000 with seed 57.
- 1280x720 image -> app CropSpec crop (as phone_lane_bdd_eval does for the app crop) -> CULane coords; slots with
  `assign_slots` (x at the crop bottom vs centre). Output `E:/week_runs/a57/bdd_labels/{img/, labels.jsonl, summary.json}`.
- Tests (`tests/lane/test_bdd_lane_labels.py`, synthetic): filter on lane type / time of day, slot assignment, crop mapping.
- QC: `--overlay 40` -> `E:/week_runs/a57/bdd_labels/overlay/`.

Reply with diff summary, pytest counts, summary.json numbers for both, paths of the overlays, wall time.
