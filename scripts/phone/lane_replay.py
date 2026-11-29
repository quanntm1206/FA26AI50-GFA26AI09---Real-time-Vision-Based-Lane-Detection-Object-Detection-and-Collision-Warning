"""PC replay of the app lane path on a phone run (app_fps_protocol_v1 amendment 4, offline stage): runs the lane student on the clip frames
of a run's lanes.csv, then replays the app timeline (cleaner -> smoother -> lastLanes, HUD interpolation) with the Python mirrors of
lane_mirror.py, and scores jaggedness / stability. Variants of the lane path (K21 / K22) are added to VARIANTS without changing the loop.

  infer          clip frame at every lanes.csv video_ms -> resize to img_w x img_h (the phone bitmap) -> app crop + model input as
                 AdasPipeline.runLaneModel / QnnLaneRuntime (cv2 INTER_LINEAR, BGR/255, NCHW) -> ORT CPU -> decode_ufldv2 -> bitmap pixels.
                 Resumable: video_ms already in --out are skipped. Needs cv2 + onnxruntime (runtime venv).
  simulate       lane results arrive at the lanes.csv video_ms, go cleaner -> smoother (variant) -> lastLanes; for every metrics.csv
                 frame HUD lanes = interpolator at that time, decision lanes = lastLanes. Writes offline_run.json (score_g3_frame
                 --offline-run format, one item per lane result, decision lanes), hud_lanes.jsonl (per frame), metrics.json.
  compare-phone  J1 / J2 / J3(decision) of the phone's lanes.csv vs the simulation (baseline check: within 10 % relative).

Metrics (decision lanes unless noted; lanes in bitmap pixels):
  J1  median over lanes and results of |x[i+1] - 2 x[i] + x[i-1]| over consecutive points ordered by y, rescaled to a 1640-wide image.
  J2  far-end jump > 40 px rate (share of consecutive result pairs), left / right = lane_stability.py far_jump_*_share_gt40px; mean of both.
  J3  p90 of the frame-to-frame |dx| of the ego boundaries at y_ref = crop_top + 0.85 crop_h (px), frames inside minutes 5-20;
      "J3" on the HUD lanes, "J3_decision" on lastLanes (the phone has no HUD log, so compare-phone compares J3_decision).
  O_over (amendment 4b, every variant) share of decision-lane points (10 px row samples along every lane, from its near end up) that fall
      inside a real vehicle box of the nearest tracks.csv frame, over the HUD frames (metrics.csv rows) of minutes 5-20. The lanes of a
      frame are the decision lanes at that time (lastLanes; the HUD lanes with lane_source=hud variants); "real" = tracks.csv rows with
      predicted == 0, class car / truck / bus / motorcycle, conf >= 0.3 (the O1 filter). null without a tracks.csv.
  far_len (amendment 4b, every variant) median lane length (y_max - y_min, px at 1080 rows) of the ego pair over all decision results.
Timing: a lane result is smoothed and pushed to the interpolator at its lanes.csv video_ms (the source frame time), a frame sees every
result with video_ms <= its own. The phone pushes at the frame that consumed the result (a few tens of ms later): not modelled.

Variants (simulate --variant): v2 = the app as in F15 (cleaner -> LaneSmoother v2); L1 = v2 with curve output (lane_curve=on: the cleaner's
quadratic sampled every 10 px); L2 = lane_smooth=v3 (LaneSmootherV3 on the cleaner's curves); L1L2 = lane_smooth=v3 lane_curve=on (same
output as L2, see L1L2Variant); L3 = v2 + lane_source=hud (lead / ego / lane events use the HUD lanes of the frame time) + lane spacing cap
4 (see L3Variant). For L3 the decision lanes are the HUD lanes: offline_run.json carries, per lane result, the HUD lanes at that result's
frame time, J3_decision is the HUD J3, and metrics.json gets "lane_gap" (gap_over_cap = phone gaps between consecutive lane results longer
than 4 frames inside minutes 5-20). The cap itself is not simulated (re-timing needs the model on other frames); the phone F16 run measures it.
Amendment 4b candidates (on top of v2, applied to the raw model lanes before the cleaner): C1 = lane_rowfilter=on (LaneRowFilter, cell = image
width / 100); O1 = lane_occlusion=on (LaneOcclusion with the boxes of the nearest tracks.csv frame to the lane video_ms: among the frames that
have rows with predicted == 0, those rows; class names as tracks.csv writes them); C1O1 = both (filter first, then occlusion). O1 variants
need <run>/tracks.csv (or --tracks).
Amendment 5 candidates (on top of v2): SD2 / SD3 = lane_window=2 / 3 (UfldV2Decoder softmax-weighted mean over argmax +- 2 / 3 cells): the raw lanes
are decoded again from the model logits, so the raw json must hold them. infer --logits-run stores, per lane result, the logits of the
argmax +- 3 cells of every present row ("logits_win", exact float32 values; enough for windows 1..3), a hand-made item may carry the
full flat float32 logits as "logits_b64". A raw json with decoded points only (an infer run without --logits-run) cannot replay SD: simulate then
writes metrics.json "sd": {"replayable": false, ...} and the lanes stay those of window 1 (= the v2 result). --logits-run recomputes the
logits through the same ORT CPU path as infer (scripts/phone/student_replica_lane.py is the TFLite / torch replica of the deployed student: it
needs tensorflow + torch, which the runtime venv does not have, and it writes decoded lanes only, so it cannot give the logits).
HS = lane_hud_smooth=on: LaneHudSmoother (1 Euro filter on 8 levels of each HUD lane slot, LaneHudSmootherMirror) on the v2 HUD lanes; only
what the HUD draws changes (hud_lanes.jsonl, J3 on the HUD lanes); the decision lanes, offline_run.json, J1, J2 and J3_decision are v2's.
Amendment 6 candidate (on top of v2): VP = lane_vp=on: after the (off) row filter / occlusion and the cleaner (K33; the filter used to run before the
cleaner, that behaviour is gone), the VP estimator (VanishingPointMirror) sees the ego pair of the CLEANED lanes (image pixels, LaneCleaner.cleanImage
mirror) and LanePlausibilityMirror filters the cleaned lanes (VP distance, jitter, ego width against the car-width virtual lane, truncation at the
lead box), then LaneSmoother v2 and the interpolator. Order: prefilter -> clean_image -> estimator.update(ego pair of the cleaned lanes) -> plausibility
(once established) -> smoother -> interpolator. The filter runs once the estimate is established (5 accepted results; before that the lanes pass), as in the app.
The lead box is the is_lead row of the tracks.csv frame nearest to the lane result's video_ms (none without tracks.csv: no truncation).
--vp-params tolvp,tolj,minw,maxw replaces the constants (default 60,6,0.9,2.6 = TOL_VP_PX, TOL_J_PX, MIN_WIDTH_RATIO, MAX_WIDTH_RATIO) to tune them
offline on minutes 0-5 (--j3-from-min 0 --j3-to-min 5); metrics.json gets "vp": {params, reasons (lanes dropped / cut per rule), results,
results_filtered, vp, vp_mad, ...}. Only the VP variant takes --vp-params.
Amendment 6 candidate VL (VP + the display fallback of lane_virtual=on, VirtualFallback.kt mirror VirtualFallbackMirror): decisions, offline_run.json,
J1 / J2 / J3 are VP's (display only). Per result the cleaned lanes that leave the VP filter say whether an ego pair (left and right nearest lane at
y_ref = 0.85 H) survived; with the state machine "no plausible ego pair for > 300 ms -> show the virtual corridor; ego pair back for >= 200 ms
-> fade out over 300 ms" every frame of hud_lanes.jsonl is {"video_ms", "lanes", "virtual": false}, and on the frames where the corridor is
shown (alpha > 0) "lanes" holds its two boundary lines (VirtualLane.lines(10), left then right) and the record gets "virtual": true,
"alpha", "vp" and "horizon_y" (the real lanes are not drawn then; J3 / O_over still use the real HUD lanes). metrics.json gets "vl": {frames,
frames_virtual, share_virtual, onsets, results, results_ego_plausible, calibration, ...}. --vl-cal JSON | FILE (VP and VL) = the calibration
of CalibrationActivity {vp_x, vp_y, x_left, x_right, image_w, image_h, created}: its VP is fixed in the estimator (the filter runs from the
first result) and the virtual lane is the calibrated corridor (scaled to the image size); without it the corridor is the car-width geometry.
Only VP and VL take --vp-params.

  D:/FA26AI71_lane_phone/venv/Scripts/python.exe scripts/phone/lane_replay.py infer --run E:/adastest_data/runs/P/F15_r1 \
      --clip D:/FA26AI71_d4/phone_e5/clips/a73_130656_20min.mp4 \
      --onnx E:/adastest_data/models/student_qdq/ufldv2s800_student_qdq_u16_pc.onnx --out D:/FA26AI71_d4/out/lane_a4/raw_f15_r1.json
  python scripts/phone/lane_replay.py simulate --raw D:/FA26AI71_d4/out/lane_a4/raw_f15_r1.json --run E:/adastest_data/runs/P/F15_r1 \
      --variant v2 --out D:/FA26AI71_d4/out/lane_a4/sim_v2
  python scripts/phone/lane_replay.py simulate --raw D:/FA26AI71_d4/out/lane_a4/raw_f15_r1.json --run E:/adastest_data/runs/P/F15_r1 \
      --variant L2 --out D:/FA26AI71_d4/out/lane_a4/sim_L2
  python scripts/phone/lane_replay.py simulate --raw D:/FA26AI71_d4/out/lane_a4/raw_f15_r1.json --run E:/adastest_data/runs/P/F15_r1 \
      --variant L3 --out D:/FA26AI71_d4/out/lane_a4/sim_L3
  python scripts/phone/lane_replay.py simulate --raw D:/FA26AI71_d4/out/lane_a4/raw_f15_r1.json --run E:/adastest_data/runs/P/F15_r1 \
      --variant C1O1 --out D:/FA26AI71_d4/out/lane_a4/sim_C1O1
  python scripts/phone/lane_replay.py compare-phone --sim D:/FA26AI71_d4/out/lane_a4/sim_v2 --run E:/adastest_data/runs/P/F15_r1
  D:/FA26AI71_lane_phone/venv/Scripts/python.exe scripts/phone/lane_replay.py infer --logits-run --run E:/adastest_data/runs/P/F15_r1 \
      --clip D:/FA26AI71_d4/phone_e5/clips/a73_130656_20min.mp4 \
      --onnx E:/adastest_data/models/student_qdq/ufldv2s800_student_qdq_u16_pc.onnx --out D:/FA26AI71_d4/out/lane_a4/raw_f15_r1_logits.json
  python scripts/phone/lane_replay.py simulate --raw D:/FA26AI71_d4/out/lane_a4/raw_f15_r1_logits.json --run E:/adastest_data/runs/P/F15_r1 \
      --variant SD2 --out D:/FA26AI71_d4/out/lane_a4/sim_SD2
  python scripts/phone/lane_replay.py simulate --raw D:/FA26AI71_d4/out/lane_a4/raw_f15_r1.json --run E:/adastest_data/runs/P/F15_r1 \
      --variant HS --out D:/FA26AI71_d4/out/lane_a4/sim_HS
  python scripts/phone/lane_replay.py simulate --raw D:/FA26AI71_d4/out/lane_a4/raw_f15_r1.json --run E:/adastest_data/runs/P/F15_r1 \
      --variant VP --vp-params 60,6,0.9,2.6 --j3-from-min 0 --j3-to-min 5 --out D:/FA26AI71_d4/out/lane_a4/sim_VP
  python scripts/phone/lane_replay.py simulate --raw D:/FA26AI71_d4/out/lane_a4/raw_f15_r1.json --run E:/adastest_data/runs/P/F15_r1 \
      --variant VL --vp-params 60,6,0.9,2.6 --out D:/FA26AI71_d4/out/lane_a4/sim_VL
  python scripts/phone/lane_replay.py simulate --raw D:/FA26AI71_d4/out/lane_a4/raw_f15_r1.json --run E:/adastest_data/runs/P/F15_r1 \
      --variant VL --vl-cal D:/FA26AI71_d4/out/lane_a4/vl_cal.json --out D:/FA26AI71_d4/out/lane_a4/sim_VL_cal

Outputs are JSON (indent 1) with a "params" block; stdout gets one JSON summary line per command (progress goes to stderr).
"""
from __future__ import annotations

import argparse
import base64
import bisect
import csv
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane_mirror as LM  # noqa: E402
from lane_stability import JUMP_PX  # noqa: E402
from score_g3_frame import Y_REF_FRAC, app_crop, ego_pair, encode_lanes, parse_lanes, read_run_items, x_at  # noqa: E402

DEFAULT_CROP_TOP = 0.17      # run.json has no lane crop (score_g3_frame --crop-top-frac 0.17)
J3_FROM_MIN, J3_TO_MIN = 5.0, 20.0
REL_TOL = 0.10
N_LANES, N_ROWS = 4, 72      # the student (scripts/lane/ufldv2_student.py)
IN_W, IN_H = 800, 320
J1_WIDTH = 1640.0
PROGRESS_EVERY = 100


# ---------------------------------------------------------------- run files


def _find_key(d, keys):
    if isinstance(d, dict):
        for k in keys:
            if k in d and isinstance(d[k], (int, float)):
                return float(d[k])
        for v in d.values():
            r = _find_key(v, keys)
            if r is not None:
                return r
    return None


def crop_top_of_run(run_dir: Path, default: float = DEFAULT_CROP_TOP) -> float:
    """Lane crop top fraction from run.json / headless.json when they carry one, else the default (0.17); AdasPipeline clamps to [0, 0.6]."""
    for name in ("headless.json", "run.json"):
        p = Path(run_dir) / name
        if p.exists():
            v = _find_key(json.loads(p.read_text(encoding="utf-8")), ("lane_crop_top", "lane_crop_top_frac", "crop_top_frac", "crop_top_fraction"))
            if v is not None:
                return min(max(v, 0.0), 0.6)
    return default


def read_results(run_dir: Path) -> list[dict]:
    """lanes.csv rows (blank video_ms skipped) in time order, lanes parsed to (N, 2) arrays."""
    items = read_run_items(Path(run_dir))
    items.sort(key=lambda r: (r["video_ms"], r["seq"]))
    for it in items:
        it["lanes"] = parse_lanes(it["lanes"])
    return items


def read_frame_ms(run_dir: Path) -> list[int]:
    """video_ms column of metrics.csv (one row per displayed frame), blank values skipped, ascending."""
    out = []
    with open(Path(run_dir) / "metrics.csv", newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if "video_ms" not in (rd.fieldnames or []):
            raise SystemExit(f"{run_dir}/metrics.csv has no video_ms column: {rd.fieldnames}")
        for r in rd:
            if r["video_ms"] != "":
                out.append(int(float(r["video_ms"])))
    out.sort()
    return out


def _lanes_to_lists(arrs) -> list[list[tuple[float, float]]]:
    return [[(float(x), float(y)) for x, y in a] for a in arrs]


def encode_raw(lanes, nd: int = 2) -> str:
    """lanes.csv string format ('x:y;x:y|x:y;x:y') with nd decimals (raw model lanes keep 2 instead of lanes.csv's 1)."""
    return "|".join(";".join(f"{x:.{nd}f}:{y:.{nd}f}" for x, y in ln) for ln in lanes)


# ---------------------------------------------------------------- metrics


def ego_x(lanes, w: float, y_ref: float) -> tuple[float | None, float | None]:
    """x of the ego boundaries (left, right) at y_ref, None where absent (ego pair as score_g3_frame)."""
    left, right = ego_pair(lanes, w, y_ref)
    return (None if left is None else x_at(left, y_ref)), (None if right is None else x_at(right, y_ref))


def y_ref_of(w: int, h: int, crop_top_frac: float) -> float:
    top, ch = app_crop(int(w), int(h), crop_top_frac)
    return top + Y_REF_FRAC * ch


def j1_jaggedness(results) -> float | None:
    """J1: median over every lane of every result of |x[i+1] - 2 x[i] + x[i-1]| (consecutive points ordered by y), px at 1640 width."""
    vals = []
    for r in results:
        scale = J1_WIDTH / float(r["img_w"])
        for ln in r["lanes"]:
            ln = np.asarray(ln, dtype=float).reshape(-1, 2)
            if len(ln) < 3:
                continue
            x = ln[np.argsort(-ln[:, 1], kind="stable"), 0]
            vals.append(np.abs(x[2:] - 2.0 * x[1:-1] + x[:-2]) * scale)
    return float(np.median(np.concatenate(vals))) if vals else None


def stability(results, crop_top_frac: float) -> dict:
    """lane_stability.run_stability applied to result dicts (same loss / far-jump definitions, consecutive results in the given order),
    plus J2 = far_jump_{left,right}_share_gt40px and their mean."""
    prev = None
    pairs = 0
    lost = {"left": 0, "right": 0}
    had = {"left": 0, "right": 0}
    jumps: dict[str, list[float]] = {"left": [], "right": []}
    img_h = None
    for r in results:
        w, h = float(r["img_w"]), float(r["img_h"])
        img_h = h
        left, right = ego_pair(r["lanes"], w, y_ref_of(int(w), int(h), crop_top_frac))
        cur = {"left": left, "right": right}
        if prev is not None:
            pairs += 1
            for s in ("left", "right"):
                if prev[s] is not None:
                    had[s] += 1
                    if cur[s] is None:
                        lost[s] += 1
                    else:
                        jumps[s].append(abs(float(cur[s][:, 1].min()) - float(prev[s][:, 1].min())))
        prev = cur
    out = {"lane_results": len(results), "pairs": pairs}
    for s in ("left", "right"):
        j = np.asarray(jumps[s], dtype=float)
        out[f"loss_{s}"] = lost[s] / had[s] if had[s] else None
        out[f"far_jump_{s}_px_median"] = float(np.median(j)) if j.size else None
        out[f"far_jump_{s}_px_p90"] = float(np.percentile(j, 90)) if j.size else None
        out[f"far_jump_{s}_share_gt{int(JUMP_PX)}px"] = float((j > JUMP_PX).mean()) if j.size else None
        out[f"far_jump_{s}_p90_rel_h"] = float(np.percentile(j, 90) / img_h) if j.size and img_h else None
    jl, jr = out[f"far_jump_left_share_gt{int(JUMP_PX)}px"], out[f"far_jump_right_share_gt{int(JUMP_PX)}px"]
    out["J2_left"], out["J2_right"] = jl, jr
    out["J2_mean"] = (jl + jr) / 2.0 if jl is not None and jr is not None else None
    return out


def j3_p90(frame_ms, series, lo_ms: float, hi_ms: float) -> dict:
    """J3: p90 of |x[k] - x[k-1]| of the ego boundaries over consecutive frames both inside [lo_ms, hi_ms] where the side exists in both;
    series[k] = (x_left | None, x_right | None) of frame k. Pooled over both sides, plus per side."""
    d: dict[str, list[float]] = {"left": [], "right": []}
    for k in range(1, len(frame_ms)):
        if frame_ms[k - 1] < lo_ms or frame_ms[k] > hi_ms:
            continue
        for si, s in enumerate(("left", "right")):
            a, b = series[k - 1][si], series[k][si]
            if a is not None and b is not None:
                d[s].append(abs(b - a))
    pooled = np.asarray(d["left"] + d["right"], dtype=float)

    def p90(v):
        return float(np.percentile(v, 90)) if len(v) else None

    return {"p90": p90(pooled), "left_p90": p90(d["left"]), "right_p90": p90(d["right"]), "n": int(pooled.size),
            "n_left": len(d["left"]), "n_right": len(d["right"])}


def held_series(results, frame_ms, crop_top_frac: float) -> list[tuple[float | None, float | None]]:
    """Ego x per frame of the decision lanes (lastLanes): the latest result with video_ms <= the frame time, none before the first."""
    ego = [ego_x(r["lanes"], float(r["img_w"]), y_ref_of(r["img_w"], r["img_h"], crop_top_frac)) for r in results]
    out = []
    j = -1
    for t in frame_ms:
        while j + 1 < len(results) and results[j + 1]["video_ms"] <= t:
            j += 1
        out.append(ego[j] if j >= 0 else (None, None))
    return out


def decision_metrics(results, frame_ms, crop_top_frac: float, window_min=(J3_FROM_MIN, J3_TO_MIN)) -> dict:
    """J1, J2 and J3_decision of decision lanes given as result dicts (video_ms, img_w, img_h, lanes arrays)."""
    st = stability(results, crop_top_frac)
    lo, hi = window_min[0] * 60000.0, window_min[1] * 60000.0
    return {"J1": j1_jaggedness(results), "J2": {"left": st["J2_left"], "right": st["J2_right"], "mean": st["J2_mean"]},
            "J3_decision": j3_p90(frame_ms, held_series(results, frame_ms, crop_top_frac), lo, hi), "stability": st}


# ---------------------------------------------------------------- tracks.csv boxes, O_over, far_len (amendment 4b)

O_OVER_STEP_PX = 10.0
FAR_LEN_ROWS = 1080.0        # far_len is reported in px of a 1080-row image


class TrackBoxes:
    """The real detector boxes of a phone run's tracks.csv: rows with predicted == 0 grouped by their video_ms (one frame per distinct
    video_ms). A box is (x1, y1, x2, y2, conf, cls) with the class name as tracks.csv writes it (car, truck, bus, ...). boxes_at(t_ms) =
    the boxes of the frame nearest to t_ms (a tie goes to the earlier frame); frames without a real row do not exist in the file, so
    they are never "nearest"."""

    def __init__(self, frames: dict):
        self.frames = {int(k): list(v) for k, v in frames.items()}
        self.times = sorted(self.frames)

    def nearest_time(self, t_ms: float) -> int | None:
        if not self.times:
            return None
        i = bisect.bisect_left(self.times, t_ms)
        cands = self.times[max(i - 1, 0):i + 1]
        return min(cands, key=lambda c: (abs(c - t_ms), c))

    def boxes_at(self, t_ms: float) -> list:
        t = self.nearest_time(t_ms)
        return [] if t is None else self.frames[t]


def read_tracks(path: Path) -> TrackBoxes | None:
    """tracks.csv -> TrackBoxes (predicted == 0 rows with a video_ms); None when the file does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    frames: dict[int, list] = {}
    need = ("video_ms", "cls", "conf", "x1", "y1", "x2", "y2", "predicted")
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        missing = [c for c in need if c not in (rd.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path} lacks columns {missing}: {rd.fieldnames}")
        for r in rd:
            if r["video_ms"] == "" or int(float(r["predicted"])) != 0:
                continue
            frames.setdefault(int(float(r["video_ms"])), []).append(
                (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]), float(r["conf"]), r["cls"]))
    return TrackBoxes(frames)


class LeadBoxes:
    """The lead box of every frame of a run's tracks.csv (amendment 6, VP truncation): rows with is_lead == 1 (predicted or not: the app's
    lead box is the lead of the latest pipeline result) grouped by video_ms. A frame without a lead row exists with no box. lead_at(t_ms)
    = the lead box (x1, y1, x2, y2, conf, cls) of the frame nearest to t_ms (a tie goes to the earlier frame), None when that frame has
    none or the file has no frame."""

    def __init__(self, frames: dict):
        self.frames = {int(k): v for k, v in frames.items()}
        self.times = sorted(self.frames)

    def nearest_time(self, t_ms: float) -> int | None:
        if not self.times:
            return None
        i = bisect.bisect_left(self.times, t_ms)
        cands = self.times[max(i - 1, 0):i + 1]
        return min(cands, key=lambda c: (abs(c - t_ms), c))

    def lead_at(self, t_ms: float):
        t = self.nearest_time(t_ms)
        return None if t is None else self.frames[t]


def read_leads(path: Path) -> LeadBoxes | None:
    """tracks.csv -> LeadBoxes (every row with a video_ms makes its frame exist; is_lead == 1 rows give the box); None without the file."""
    path = Path(path)
    if not path.exists():
        return None
    frames: dict[int, tuple | None] = {}
    need = ("video_ms", "cls", "conf", "x1", "y1", "x2", "y2", "is_lead")
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        missing = [c for c in need if c not in (rd.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path} lacks columns {missing}: {rd.fieldnames}")
        for r in rd:
            if r["video_ms"] == "":
                continue
            t = int(float(r["video_ms"]))
            frames.setdefault(t, None)
            if int(float(r["is_lead"])) == 1:
                frames[t] = (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]), float(r["conf"]), r["cls"])
    return LeadBoxes(frames)


def vehicle_box_array(boxes) -> np.ndarray:
    """(m, 4) array of the vehicle boxes O1 / O_over use (class car / truck / bus / motorcycle, conf >= 0.3)."""
    return np.asarray(LM.occlusion_vehicle_boxes(boxes), dtype=float).reshape(-1, 4)


def row_samples(lane, step: float = O_OVER_STEP_PX) -> tuple[np.ndarray, np.ndarray]:
    """Samples of a lane every `step` px of y from its near end (largest y) up to its far end (never beyond it): x by linear
    interpolation of the polyline. Returns (xs, ys); empty arrays for an empty lane."""
    a = np.asarray(lane, dtype=float).reshape(-1, 2)
    if len(a) == 0:
        return np.zeros(0), np.zeros(0)
    a = a[np.argsort(a[:, 1], kind="stable")]
    y_lo, y_hi = float(a[0, 1]), float(a[-1, 1])
    n = int(math.floor((y_hi - y_lo) / step + 1e-9)) + 1
    ys = y_hi - step * np.arange(n)
    return np.interp(ys, a[:, 1], a[:, 0]), ys


def o_over_counts(lanes, vehicle_boxes: np.ndarray) -> tuple[int, int]:
    """(samples inside a vehicle box, samples) of the 10 px row samples of every lane; a sample is inside when x1 <= x <= x2 and y1 <= y <= y2."""
    inside = total = 0
    for ln in lanes:
        xs, ys = row_samples(ln)
        total += len(xs)
        if len(xs) and len(vehicle_boxes):
            b = vehicle_boxes
            hit = ((xs[:, None] >= b[None, :, 0]) & (xs[:, None] <= b[None, :, 2])
                   & (ys[:, None] >= b[None, :, 1]) & (ys[:, None] <= b[None, :, 3])).any(axis=1)
            inside += int(hit.sum())
    return inside, total


def far_len(results, crop_top_frac: float) -> dict:
    """far_len: median over the ego-pair lanes of all results of the lane length (y_max - y_min of its points) in px of a 1080-row image
    (length * 1080 / img_h); pooled over both sides, plus per side."""
    vals: dict[str, list[float]] = {"left": [], "right": []}
    for r in results:
        w, h = float(r["img_w"]), float(r["img_h"])
        left, right = ego_pair(r["lanes"], w, y_ref_of(int(w), int(h), crop_top_frac))
        for side, ln in (("left", left), ("right", right)):
            if ln is not None and len(ln):
                vals[side].append(float(ln[:, 1].max() - ln[:, 1].min()) * FAR_LEN_ROWS / h)

    def med(v):
        return float(np.median(v)) if len(v) else None

    pooled = vals["left"] + vals["right"]
    return {"median": med(pooled), "left_median": med(vals["left"]), "right_median": med(vals["right"]), "n": len(pooled),
            "n_left": len(vals["left"]), "n_right": len(vals["right"]), "rows": FAR_LEN_ROWS}


# ---------------------------------------------------------------- variants


@dataclass
class Crop:
    """The app lane crop of a result: Rect(left, top, left + width, top + height) in bitmap pixels (AdasPipeline.runLaneModel)."""
    left: int
    top: int
    width: int
    height: int
    img_w: int
    img_h: int


class V2Variant:
    """lane_smooth=v2 as in AdasPipeline: cleanImage -> LaneSmoother(hold 400 ms, grow 0.3) -> lastLanes, interpolator pushed with the
    smoothed lanes. A variant has on_result(raw_lanes, t_ms, crop) -> decision lanes and hud_at(t_ms) -> HUD lanes (lists of (x, y)).
    decision_source "last" = the decision lanes are the last result (lane_source=last); "hud" = the HUD lanes of the frame time
    (lane_source=hud, simulate then takes hud_at as the decision lanes). cap_n = lane spacing cap whose phone gaps are reported."""

    decision_source = "last"
    cap_n = None
    # amendment 4b: C1 (lane_rowfilter) / O1 (lane_occlusion) on the raw model lanes before the cleaner; boxes_at(t_ms) -> tracks.csv boxes
    row_filter = False
    occlusion = False
    boxes_at = None
    # amendment 5: SD = cells each side of the argmax in the decoder (needs logits in the raw json); HS = HUD lanes through LaneHudSmoother
    decode_window = 1
    hud_smooth = False

    def __init__(self):
        self.smoother = LM.LaneSmootherMirror.v2()
        self.interp = LM.LaneInterpolatorMirror()

    def prefilter(self, raw_lanes, t_ms: int, crop: Crop):
        """lane_rowfilter then lane_occlusion (AdasPipeline.runLaneModel order); both off = the raw lanes unchanged."""
        if self.row_filter:
            raw_lanes = LM.lane_row_filter(raw_lanes, crop.img_w / LM.ROWFILTER_GRID)
        if self.occlusion:
            raw_lanes = LM.lane_occlusion(raw_lanes, self.boxes_at(t_ms) if self.boxes_at else [])
        return raw_lanes

    def on_result(self, raw_lanes, t_ms: int, crop: Crop):
        raw_lanes = self.prefilter(raw_lanes, t_ms, crop)
        lanes = LM.clean_image(raw_lanes, crop.width / LM.ORI_W, crop.height / LM.ORI_H, float(crop.left), float(crop.top))
        lanes = self.smoother.smooth(lanes, t_ms)
        self.interp.push(lanes, t_ms)
        return lanes

    def hud_at(self, t_ms: int):
        return self.interp.at(t_ms)


class L1Variant(V2Variant):
    """L1 (amendment 4) = lane_smooth=v2 + lane_curve=on: the cleaner's final quadratic of every lane (LaneCleaner.cleanImageCurves)
    sampled every 10 px from its near end to its far end replaces the cleaned points (no raw-point jaggedness), then LaneSmoother v2 and
    the interpolator as in v2. LaneSmoother matches lanes on shared rounded rows, so samples on different y grids match less often than
    cleaned points on the student's fixed row anchors: that effect is part of what this variant measures."""

    def on_result(self, raw_lanes, t_ms: int, crop: Crop):
        curves = LM.clean_image_curves(raw_lanes, crop.width / LM.ORI_W, crop.height / LM.ORI_H, float(crop.left), float(crop.top))
        lanes = self.smoother.smooth([c.sample() for c in curves], t_ms)
        self.interp.push(lanes, t_ms)
        return lanes


class L2Variant:
    """L2 (amendment 4) = lane_smooth=v3: LaneSmootherV3 (per-slot Kalman filter on the cleaner's curve coefficients, gating, rate-limited
    length, hold 400 ms) in place of LaneSmoother; its output is the filtered curves sampled every 10 px; the interpolator is pushed
    with them as in v2 (HUD interpolation stays on for v3)."""

    def __init__(self):
        self.smoother = LM.LaneSmootherV3Mirror()
        self.interp = LM.LaneInterpolatorMirror()

    def on_result(self, raw_lanes, t_ms: int, crop: Crop):
        curves = LM.clean_image_curves(raw_lanes, crop.width / LM.ORI_W, crop.height / LM.ORI_H, float(crop.left), float(crop.top))
        lanes = self.smoother.smooth(curves, t_ms, float(crop.img_w), float(crop.top), float(crop.height))
        self.interp.push(lanes, t_ms)
        return lanes

    def hud_at(self, t_ms: int):
        return self.interp.at(t_ms)


class L1L2Variant(L2Variant):
    """L1L2 = lane_smooth=v3 + lane_curve=on. v3 always filters and draws the sampled curves, so the output equals L2's; the name is the
    registered combination of the two candidates (app extras lane_smooth=v3 lane_curve=on)."""


LANE_CAP_N = 4     # L3: lane_every_max registered for the candidate (amendment 4: "lane spacing N capped at 4")


class L3Variant(V2Variant):
    """L3 (amendment 4) = lane_source=hud + lane_every_max=4 on top of lane_smooth=v2. The lane smoothing is v2's, so every lane result is
    the same as v2's; what changes is which lanes the lead selection / ego lane / lane events see: the HUD lanes of the frame time
    (LaneInterpolator output) instead of the last result. simulate therefore takes hud_at(t) as the decision lanes (decision_source "hud").
    The spacing cap needs the model on other frames, so it is not simulated: the phone's own gaps between lane results are kept and the
    ones longer than cap_n frames are counted (gap_over_cap, see lane_gap_stats); the phone F16 run measures the effect of the cap."""

    decision_source = "hud"
    cap_n = LANE_CAP_N


VARIANTS = {"v2": V2Variant, "L1": L1Variant, "L2": L2Variant, "L1L2": L1L2Variant, "L3": L3Variant}   # name -> zero-argument factory


class C1Variant(V2Variant):
    """C1 (amendment 4b) = lane_smooth=v2 + lane_rowfilter=on: the row-continuity filter on the raw model lanes (cell = image width / 100),
    then the cleaner, LaneSmoother v2 and the interpolator as in v2."""

    row_filter = True


class O1Variant(V2Variant):
    """O1 (amendment 4b) = lane_smooth=v2 + lane_occlusion=on: the raw model lanes are cut by the vehicle boxes of the nearest tracks.csv
    frame to the result's video_ms (simulate sets boxes_at from <run>/tracks.csv), then the cleaner, LaneSmoother v2 and the interpolator."""

    occlusion = True


class C1O1Variant(V2Variant):
    """C1O1 = lane_rowfilter=on + lane_occlusion=on: row filter first, then occlusion, then the v2 path."""

    row_filter = True
    occlusion = True


VARIANTS.update({"C1": C1Variant, "O1": O1Variant, "C1O1": C1O1Variant})
VARIANTS.update({"A1": lambda: A1Variant(), "A2": lambda: A2Variant(), "A1A2": lambda: A1A2Variant()})


class SD2Variant(V2Variant):
    """SD2 (amendment 5) = lane_smooth=v2 + lane_window=2: UfldV2Decoder's softmax-weighted mean over argmax +- 2 cells; simulate decodes the
    raw logits again with this window (raw json from infer --logits-run), then the v2 path."""

    decode_window = 2


class SD3Variant(V2Variant):
    """SD3 = lane_smooth=v2 + lane_window=3 (argmax +- 3 cells)."""

    decode_window = 3


class A1Variant(V2Variant):
    """A1 (amendment 11) = lane_smooth=v2 + lane_exist_margin=tau: UfldV2Decoder also keeps rows with exist_on - exist_off > -tau that
    continue a kept row (<= 2 rows below, argmax within 3 cells); simulate decodes the stored logits of every row again (infer --logits-all).
    tau from --exist-margin (default 1.0)."""

    exist_margin = 1.0

    def set_exist_margin(self, tau: float) -> None:
        self.exist_margin = float(tau)


class A2Variant(V2Variant):
    """A2 (amendment 11) = lane_smooth=v2 + lane_grow=1: LaneSmoother v2 with grow rate 1.0 (far end follows the model at once; hold 400 ms
    and the instant shrink unchanged)."""

    def __init__(self):
        super().__init__()
        self.smoother = LM.LaneSmootherMirror(grow_rate=1.0)


class A1A2Variant(A2Variant, A1Variant):
    """A1A2 = lane_exist_margin=tau + lane_grow=1."""


class HSVariant(V2Variant):
    """HS (amendment 5) = lane_smooth=v2 + lane_hud_smooth=on: the HUD lanes (LaneInterpolator output at the frame time) go through
    LaneHudSmoother (LaneHudSmootherMirror) with the lane crop of the last result. Display only: lane results, decision lanes and
    offline_run.json are v2's; hud_at / hud_lanes.jsonl / J3 (HUD) are the smoothed ones. hud_at must be called once per frame in time order."""

    hud_smooth = True

    def __init__(self):
        super().__init__()
        self.hud_smoother = LM.LaneHudSmootherMirror()
        self._crop: Crop | None = None

    def on_result(self, raw_lanes, t_ms: int, crop: Crop):
        self._crop = crop
        return super().on_result(raw_lanes, t_ms, crop)

    def hud_at(self, t_ms: int):
        lanes = super().hud_at(t_ms)
        c = self._crop
        if c is None:
            return lanes
        return self.hud_smoother.smooth(lanes, t_ms, float(c.img_w), float(c.top), float(c.height))


VARIANTS.update({"SD2": SD2Variant, "SD3": SD3Variant, "HS": HSVariant})


class LDVariant(V2Variant):
    """LD (amendment 8 B) = lane_smooth=v2 + lane_hud_smooth=fit: the HUD lanes (LaneInterpolator output at the frame time) are refitted
    with the shared road model of LaneDisplayFitMirror (TAU / TOLR from --ld-params). Display only, as HS: lane results, decision lanes
    and offline_run.json are v2's. hud_at must be called once per frame in time order."""

    hud_smooth = True

    def __init__(self):
        super().__init__()
        self.ld_params = {"tau_ms": 100.0, "tol_rms": None}
        self.fitter = LM.LaneDisplayFitMirror(**self.ld_params)
        self._crop: Crop | None = None

    def set_ld_params(self, params: dict) -> None:
        self.ld_params = {**self.ld_params, **params}
        self.fitter = LM.LaneDisplayFitMirror(**self.ld_params)

    def on_result(self, raw_lanes, t_ms: int, crop: Crop):
        self._crop = crop
        return super().on_result(raw_lanes, t_ms, crop)

    def hud_at(self, t_ms: int):
        lanes = super().hud_at(t_ms)
        c = self._crop
        if c is None:
            return lanes
        return self.fitter.fit(lanes, t_ms, float(c.img_h), float(c.top), float(c.height))


VARIANTS["LD"] = LDVariant


def parse_ld_params(s: str) -> dict:
    """--ld-params TAU,TOLR (ms, px; TOLR 'none' = no limit)."""
    tau, tol = s.split(",")
    return {"tau_ms": float(tau), "tol_rms": None if tol.strip().lower() == "none" else float(tol)}


CAR_WIDTH_M = 1.8             # VirtualLane.DEFAULT_CAR_WIDTH_M
CAM_H_M = 1.5                 # DepthTtcStage.A73_CAM_H_M, the camera height AdasPipeline gives VirtualLane.fromGeometry
REF_FY, REF_WIDTH = 2663.16, 4000.0   # RangeSizePrior.REF_FY / REF_WIDTH: fyForFrameWidth(w) = REF_FY * w / REF_WIDTH (cancels in the corridor)
VP_PARAM_KEYS = ("tol_vp_px", "tol_j_px", "min_width_ratio", "max_width_ratio")   # order of --vp-params tolvp,tolj,minw,maxw


def fy_for_frame_width(w: int) -> float:
    """RangeSizePrior.fyForFrameWidth without an override."""
    return REF_FY * (w / REF_WIDTH)


def parse_vp_params(s: str) -> dict:
    """--vp-params 'tolvp,tolj,minw,maxw' -> {tol_vp_px, tol_j_px, min_width_ratio, max_width_ratio} (all > 0, minw < maxw)."""
    parts = [p.strip() for p in str(s).split(",")]
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        raise SystemExit(f"--vp-params {s!r}: need 4 numbers tolvp,tolj,minw,maxw")
    if len(vals) != 4:
        raise SystemExit(f"--vp-params {s!r}: need 4 numbers tolvp,tolj,minw,maxw, got {len(vals)}")
    tolvp, tolj, minw, maxw = vals
    if not (tolvp > 0 and tolj > 0 and 0 < minw < maxw):
        raise SystemExit(f"--vp-params {s!r}: tolvp and tolj must be > 0 and 0 < minw < maxw")
    return dict(zip(VP_PARAM_KEYS, vals))


class VirtualFallbackMirror:
    """VirtualFallback.kt (lane_virtual=on): update(t_ms, ego_plausible) -> alpha 0..1 of the virtual corridor. No plausible ego pair for more
    than lost_ms (300) shows it (alpha 1); once the ego pair has been back for at least back_ms (200) without a break it fades out linearly
    over fade_ms (300); a loss during the fade snaps back to alpha 1, a loss while waiting for back_ms restarts that wait."""

    LOST_MS, BACK_MS, FADE_MS = 300, 200, 300

    def __init__(self, lost_ms: int = LOST_MS, back_ms: int = BACK_MS, fade_ms: int = FADE_MS):
        if lost_ms < 0 or back_ms < 0 or fade_ms <= 0:
            raise ValueError(f"lost {lost_ms}, back {back_ms}, fade {fade_ms}")
        self.lost_ms, self.back_ms, self.fade_ms = lost_ms, back_ms, fade_ms
        self.reset()

    def reset(self) -> None:
        self.shown = False
        self._lost_since = None
        self._back_since = None
        self._fade_start = None

    def update(self, t_ms: float, ego_plausible: bool) -> float:
        if not self.shown:
            if ego_plausible:
                self._lost_since = None
            else:
                if self._lost_since is None:
                    self._lost_since = t_ms
                if t_ms - self._lost_since > self.lost_ms:
                    self.shown = True
                    self._lost_since = self._back_since = self._fade_start = None
            return 1.0 if self.shown else 0.0
        if ego_plausible:
            if self._back_since is None:
                self._back_since = t_ms
            if self._fade_start is None and t_ms - self._back_since >= self.back_ms:
                self._fade_start = t_ms
        else:
            self._back_since = None
            self._fade_start = None
        if self._fade_start is None:
            return 1.0
        a = 1.0 - (t_ms - self._fade_start) / self.fade_ms
        if a <= 0.0:
            self.reset()
            return 0.0
        return a


VL_CAL_KEYS = ("vp_x", "vp_y", "x_left", "x_right", "image_w", "image_h")


def parse_vl_cal(s: str) -> dict:
    """--vl-cal JSON text or the path of a JSON file -> {vp_x, vp_y, x_left, x_right, image_w, image_h, created} (the calibration of
    CalibrationActivity / the vl_cal extra, validated as VirtualLaneCalibration.Result: finite, vp_y < image_h, x_left < x_right)."""
    text = str(s).strip()
    if not text.startswith("{"):
        p = Path(text)
        if not p.is_file():
            raise SystemExit(f"--vl-cal {text!r}: neither a JSON object nor an existing file")
        text = p.read_text(encoding="utf-8")
    try:
        d = json.loads(text)
    except ValueError as e:
        raise SystemExit(f"--vl-cal: invalid JSON: {e}")
    if not isinstance(d, dict):
        raise SystemExit("--vl-cal: JSON object expected")
    missing = [k for k in VL_CAL_KEYS if k not in d]
    if missing:
        raise SystemExit(f"--vl-cal lacks {missing}")
    try:
        cal = {k: float(d[k]) for k in VL_CAL_KEYS}
    except (TypeError, ValueError):
        raise SystemExit(f"--vl-cal: numbers expected for {list(VL_CAL_KEYS)}")
    if not all(math.isfinite(v) for v in cal.values()):
        raise SystemExit("--vl-cal: values must be finite")
    if cal["image_w"] <= 0 or cal["image_h"] <= 0 or cal["image_w"] != int(cal["image_w"]) or cal["image_h"] != int(cal["image_h"]):
        raise SystemExit("--vl-cal: image_w / image_h must be positive integers")
    if not cal["vp_y"] < cal["image_h"]:
        raise SystemExit(f"--vl-cal: vp_y {cal['vp_y']} is not above the bottom row {cal['image_h']}")
    if not cal["x_left"] < cal["x_right"]:
        raise SystemExit(f"--vl-cal: x_left {cal['x_left']} must be left of x_right {cal['x_right']}")
    cal["image_w"], cal["image_h"] = int(cal["image_w"]), int(cal["image_h"])
    cal["created"] = d.get("created")
    return cal


def scale_calibration(cal: dict, w: int, h: int) -> dict:
    """VirtualLaneCalibration.Result.scaledTo: pixel values scaled with the frame size (x with w, y with h)."""
    if (w, h) == (cal["image_w"], cal["image_h"]):
        return cal
    sx, sy = w / cal["image_w"], h / cal["image_h"]
    return {**cal, "vp_x": cal["vp_x"] * sx, "vp_y": cal["vp_y"] * sy, "x_left": cal["x_left"] * sx, "x_right": cal["x_right"] * sx,
            "image_w": w, "image_h": h}


class VPVariant(V2Variant):
    """VP (amendment 6, K33) = lane_smooth=v2 + lane_vp=on. After the (off) row filter / occlusion and the cleaner (clean_image), the VP estimator
    (VanishingPointMirror, one per image size) sees the ego pair of the CLEANED lanes at y_ref = 0.85 H (image pixels, the frame of the VP, the
    virtual lane and the lead box); once it is established (5 accepted results) the cleaned lanes go through LanePlausibilityMirror with the
    car-width virtual lane built from the estimate (VirtualLaneMirror.from_geometry) and the lead box of the tracks.csv frame nearest to the
    result (simulate sets lead_at); then LaneSmoother v2 and the interpolator as in v2. Before the estimate is established the cleaned lanes pass
    unchanged, as in AdasPipeline.vpStage. The pre-cleaner behaviour of K30 is not kept. set_vp_params replaces the constants
    (tolvp, tolj, minw, maxw). set_calibration (CAL, --vl-cal): the calibrated VP is the estimator's fixed point (established from the first
    result) and the virtual lane is the calibrated corridor, both scaled to the image size, as AdasPipeline.setVirtualCalibration."""

    vp_filter = True
    lead_at = None
    calibration = None

    def __init__(self):
        super().__init__()
        self.vp_params = {"tol_vp_px": LM.PLAUS_TOL_VP_PX, "tol_j_px": LM.PLAUS_TOL_J_PX,
                          "min_width_ratio": LM.PLAUS_MIN_WIDTH_RATIO, "max_width_ratio": LM.PLAUS_MAX_WIDTH_RATIO}
        self.plaus = LM.LanePlausibilityMirror(**self.vp_params)
        self.estimator: LM.VanishingPointMirror | None = None
        self.reasons = {k: 0 for k in LM.PLAUS_REASONS}
        self.results = 0
        self.results_filtered = 0
        self.lanes_in = 0
        self.lanes_out = 0
        self.established_at: int | None = None

    def set_vp_params(self, params: dict) -> None:
        unknown = set(params) - set(VP_PARAM_KEYS)
        if unknown:
            raise SystemExit(f"unknown vp params {sorted(unknown)}; known: {list(VP_PARAM_KEYS)}")
        self.vp_params = {**self.vp_params, **params}
        self.plaus = LM.LanePlausibilityMirror(**self.vp_params)

    def set_calibration(self, cal: dict | None) -> None:
        self.calibration = cal
        self.estimator = None

    def _new_estimator(self, w: int, h: int) -> "LM.VanishingPointMirror":
        est = LM.VanishingPointMirror(w, h)
        if self.calibration is not None:
            s = scale_calibration(self.calibration, w, h)
            est.set_fixed(s["vp_x"], s["vp_y"])
        return est

    def _virtual(self, vp, w: int, h: int) -> "LM.VirtualLaneMirror":
        """AdasPipeline.virtualFor: the calibrated corridor when there is a calibration, else the car-width geometry."""
        if self.calibration is not None:
            s = scale_calibration(self.calibration, w, h)
            return LM.VirtualLaneMirror.from_calibration(vp, s["x_left"], s["x_right"], w, h)
        return LM.VirtualLaneMirror.from_geometry(vp, w, h, CAR_WIDTH_M, CAM_H_M, fy_for_frame_width(w))

    def on_result(self, raw_lanes, t_ms: int, crop: Crop):
        """AdasPipeline.runLaneModel with lane_vp: prefilter (row filter / occlusion, both off here) -> clean_image -> estimator.update(ego
        pair of the CLEANED lanes) -> plausibility on the cleaned lanes (once established) -> after_vp hook -> smoother -> interpolator."""
        raw_lanes = self.prefilter(raw_lanes, t_ms, crop)
        lanes = LM.clean_image(raw_lanes, crop.width / LM.ORI_W, crop.height / LM.ORI_H, float(crop.left), float(crop.top))
        w, h = crop.img_w, crop.img_h
        est = self.estimator
        if est is None or (est.image_w, est.image_h) != (w, h):
            est = self.estimator = self._new_estimator(w, h)
        left, right = LM.plausibility_ego_pair(lanes, float(w), LM.PLAUS_Y_REF_FRAC * h)
        est.update(left, right)
        self.results += 1
        if est.is_established():
            if self.established_at is None:
                self.established_at = self.results - 1
            vp = est.vp()
            virtual = self._virtual(vp, w, h)
            lead = self.lead_at(t_ms) if self.lead_at is not None else None
            n_in = len(lanes)
            lanes, reasons = self.plaus.apply(lanes, vp, virtual, lead)
            for k, v in reasons.items():
                self.reasons[k] += v
            self.results_filtered += 1
            self.lanes_in += n_in
            self.lanes_out += len(lanes)
        self.after_vp(lanes, crop)
        lanes = self.smoother.smooth(lanes, t_ms)
        self.interp.push(lanes, t_ms)
        return lanes

    def after_vp(self, lanes, crop: Crop) -> None:
        """Hook: the cleaned lanes that leave the VP stage (before the smoother); VL records the ego-pair flag here."""

    def vp_summary(self) -> dict:
        est = self.estimator
        return {
            "params": {**self.vp_params, "y_ref_frac": LM.PLAUS_Y_REF_FRAC, "car_width_m": CAR_WIDTH_M, "cam_h_m": CAM_H_M,
                       "fy": "RangeSizePrior.fyForFrameWidth = 2663.16 * W / 4000 (cancels: fx = fy)",
                       "min_accepted": LM.VP_MIN_ACCEPTED, "window": LM.VP_WINDOW, "lower_share": LM.VP_LOWER_SHARE,
                       "filter_starts": "once the estimate is established (>= min_accepted accepted results); earlier results pass unchanged"},
            "results": self.results, "results_filtered": self.results_filtered, "established_at_result": self.established_at,
            "lanes_in": self.lanes_in, "lanes_out": self.lanes_out, "reasons": dict(self.reasons),
            "vp": list(est.vp()) if est is not None else None,
            "vp_mad": list(est.mad()) if est is not None and est.mad() is not None else None,
            "vp_accepted": est.count() if est is not None else 0,
        }


VARIANTS["VP"] = VPVariant


class VLVariant(VPVariant):
    """VL (amendment 6) = VP + the display fallback of lane_virtual=on. Decisions, the lanes of offline_run.json and J1 / J2 / J3 are VP's.
    after_vp records, per lane result, whether an ego pair (left and right nearest lane at y_ref = 0.85 H, plausibility_ego_pair) survived the
    VP filter in the cleaned lanes (AdasPipeline.lastEgoPlausible); frame_record feeds that flag to VirtualFallbackMirror at every frame time (once per frame, in
    time order: simulate's emit) and, while the corridor is shown (alpha > 0), replaces the frame's lanes in hud_lanes.jsonl by the two
    boundary lines of the virtual lane through the VP estimate (VirtualLaneMirror.lines(10): left, then right) with "virtual": true."""

    virtual_fallback = True

    def __init__(self):
        super().__init__()
        self.fallback = VirtualFallbackMirror()
        self.ego_plausible: bool | None = None       # of the latest lane result; None before the first
        self._wh: tuple[int, int] | None = None
        self.vl_frames = 0
        self.vl_frames_virtual = 0
        self.vl_onsets = 0
        self.vl_results = 0
        self.vl_results_ego = 0

    def after_vp(self, lanes, crop: Crop) -> None:
        w, h = crop.img_w, crop.img_h
        left, right = LM.plausibility_ego_pair(lanes, float(w), LM.PLAUS_Y_REF_FRAC * h)
        self.ego_plausible = left is not None and right is not None
        self._wh = (w, h)
        self.vl_results += 1
        self.vl_results_ego += bool(self.ego_plausible)

    def frame_record(self, t_ms: int, lanes_str: str) -> dict:
        """The hud_lanes.jsonl record of the frame at t_ms whose real HUD lanes are lanes_str."""
        was = self.fallback.shown
        alpha = 0.0 if self.ego_plausible is None else self.fallback.update(t_ms, self.ego_plausible)
        self.vl_frames += 1
        rec = {"video_ms": t_ms, "lanes": lanes_str, "virtual": False}
        if alpha > 0.0 and self._wh is not None:
            w, h = self._wh
            est = self.estimator
            vp = est.vp() if est is not None else (w / 2.0, LM.VP_FALLBACK_HORIZON_FRAC * h)
            left, right = self._virtual(vp, w, h).lines(10.0)
            rec.update({"lanes": encode_lanes([left, right]) if left and right else "", "virtual": True, "alpha": round(alpha, 4),
                        "vp": [round(float(vp[0]), 2), round(float(vp[1]), 2)], "horizon_y": round(float(vp[1]), 2)})
            self.vl_frames_virtual += 1
            if not was:
                self.vl_onsets += 1
        return rec

    def vl_summary(self) -> dict:
        return {
            "params": {"lost_ms": self.fallback.lost_ms, "back_ms": self.fallback.back_ms, "fade_ms": self.fallback.fade_ms,
                       "line_step_px": 10.0, "line_end_frac": LM.VL_END_FRAC,
                       "ego_pair": "left and right nearest lane at y_ref = 0.85 H of the cleaned lanes that leave the VP filter (before the smoother)"},
            "frames": self.vl_frames, "frames_virtual": self.vl_frames_virtual,
            "share_virtual": self.vl_frames_virtual / self.vl_frames if self.vl_frames else None,
            "onsets": self.vl_onsets, "results": self.vl_results, "results_ego_plausible": self.vl_results_ego,
            "calibration": {k: self.calibration[k] for k in (*VL_CAL_KEYS, "created")} if self.calibration is not None else "geometry",
        }


VARIANTS["VL"] = VLVariant


def lane_gap_stats(result_ms, frame_ms, cap_n: int = LANE_CAP_N, window_ms=None) -> dict:
    """Gaps between consecutive lane results in frames (frames with result_ms[i] < t <= result_ms[i + 1], the phone's lane spacing) and
    how many exceed cap_n; only pairs with both results inside window_ms = (lo, hi) when given."""
    import bisect

    rs = [t for t in sorted(result_ms) if window_ms is None or window_ms[0] <= t <= window_ms[1]]
    fs = sorted(frame_ms)
    gaps = [bisect.bisect_right(fs, b) - bisect.bisect_right(fs, a) for a, b in zip(rs, rs[1:])]
    over = [g for g in gaps if g > cap_n]
    return {"cap_n": cap_n, "gaps": len(gaps), "gap_over_cap": len(over),
            "gap_over_cap_share": len(over) / len(gaps) if gaps else None,
            "gap_frames_max": max(gaps) if gaps else None,
            "gap_frames_median": float(np.median(gaps)) if gaps else None}


# ---------------------------------------------------------------- infer


def lane_input_rows(top: int, ch: int) -> int:
    """First image row of the model input: crop.top + Math.round(270 * ch / 590) (the CLRNet cut inside the CULane-aspect crop)."""
    return top + int(math.floor(LM.CUT * ch / LM.ORI_H + 0.5))


def preprocess(img_bgr: np.ndarray, top: int, ch: int, in_w: int = IN_W, in_h: int = IN_H) -> np.ndarray:
    """Crop rows [lane_input_rows, top + ch) of the full-width bitmap, cv2 INTER_LINEAR to in_w x in_h, BGR / 255, NCHW float32 (1, 3, in_h, in_w)."""
    import cv2

    c0 = lane_input_rows(top, ch)
    x = cv2.resize(img_bgr[c0:top + ch, :], (in_w, in_h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1))[None]


def infer_grid(outputs: dict) -> int:
    """Grid size from the flat output length: lanes * rows * (grid + 2)."""
    if "loc" in outputs and "exist" in outputs:
        return int(np.asarray(outputs["loc"]).size // (N_LANES * N_ROWS))
    flat = outputs["logits"] if "logits" in outputs else next(iter(outputs.values()))
    per_row = np.asarray(flat).size / (N_LANES * N_ROWS)
    if per_row != int(per_row) or per_row < 3:
        raise ValueError(f"output of {np.asarray(flat).size} values does not fit {N_LANES} lanes x {N_ROWS} rows x (grid + 2)")
    return int(per_row) - 2


def infer_frame_ex(run_model, img_bgr: np.ndarray, crop_top_frac: float, in_w: int = IN_W, in_h: int = IN_H, grid: int | None = None,
                   window: int = 1):
    """infer_frame that also returns the model outputs and the grid: (lanes in bitmap pixels, outputs, grid). `window` as UfldV2Decoder."""
    h, w = img_bgr.shape[:2]
    top, ch = app_crop(w, h, crop_top_frac)
    outputs = run_model(preprocess(img_bgr, top, ch, in_w, in_h))
    g = grid or infer_grid(outputs)
    lanes = LM.decode_ufldv2(outputs, g, lanes=N_LANES, rows=N_ROWS, window=window)
    return LM.map_to_bitmap(lanes, 0, top, w, ch), outputs, g


def infer_frame(run_model, img_bgr: np.ndarray, crop_top_frac: float, in_w: int = IN_W, in_h: int = IN_H, grid: int | None = None):
    """Lanes in bitmap pixels of one bitmap (img_h, img_w, 3 BGR), as the app: run_model(NCHW float32) -> {output name: array}."""
    return infer_frame_ex(run_model, img_bgr, crop_top_frac, in_w, in_h, grid)[0]


# ---------------------------------------------------------------- logits of a lane result (amendment 5, SD)

LOGITS_HALF = 3              # cells kept each side of the argmax: SD3 is the widest window
LOGITS_FAR = -1.0e30         # loc value of a cell that was not kept (never inside a window <= LOGITS_HALF)


def compact_logits(outputs: dict, grid: int, lanes: int = N_LANES, rows: int = N_ROWS, half: int = LOGITS_HALF,
                   all_rows: bool = False) -> dict:
    """The part of the student's logits UfldV2Decoder reads with a window <= half: per (lane, row) whether the row is present
    (exist[1] > exist[0]), its argmax cell (first maximum, as decode_ufldv2) and the loc values of the cells best - half .. best + half
    (LOGITS_FAR outside the grid; 0 for absent rows). Strings with 9 significant digits (float32 round trip), one line per result."""
    loc, ex = LM._split_outputs(outputs, lanes, rows, grid)
    present = ex[..., 1] > ex[..., 0]
    best = np.argmax(loc, axis=2)
    idx = best[..., None] + np.arange(-half, half + 1)
    inside = (idx >= 0) & (idx < grid)
    vals = np.where(inside, np.take_along_axis(loc, np.clip(idx, 0, grid - 1), axis=2), np.float32(LOGITS_FAR))
    if not all_rows:
        vals = np.where(present[..., None], vals, np.float32(0.0))
    vals = vals.astype(np.float32)
    d = {"grid": int(grid), "lanes": int(lanes), "rows": int(rows), "half": int(half),
         "present": "".join("1" if p else "0" for p in present.reshape(-1)),
         "best": " ".join(str(int(b)) for b in best.reshape(-1)),
         "vals": " ".join(f"{float(v):.9g}" for v in vals.reshape(-1))}
    if all_rows:
        # amendment 11 (A1, lane_exist_margin): loc cells of EVERY row + the exact exist logits, so rows the decoder dropped can be decoded
        d["all_rows"] = True
        d["exist"] = " ".join(f"{float(v):.9g}" for v in np.asarray(ex, dtype=np.float32).reshape(-1))
    return d


def expand_logits(win: dict) -> np.ndarray:
    """Flat float32 logits (loc then exist) rebuilt from compact_logits: kept cells at their place, the others LOGITS_FAR, exist = (-5, 5)
    for present rows and (5, -5) for absent ones. decode_ufldv2 on it with a window <= win["half"] gives the decode of the full logits."""
    lanes, rows, grid, half = int(win["lanes"]), int(win["rows"]), int(win["grid"]), int(win["half"])
    present = (np.frombuffer(win["present"].encode("ascii"), dtype=np.uint8) == ord("1")).reshape(lanes, rows)
    best = np.asarray(win["best"].split(), dtype=np.int64).reshape(lanes, rows)
    vals = np.asarray(win["vals"].split(), dtype=np.float32).reshape(lanes, rows, 2 * half + 1)
    loc = np.full((lanes, rows, grid), LOGITS_FAR, dtype=np.float32)
    all_rows = bool(win.get("all_rows"))
    for l, r in zip(*np.nonzero(np.ones_like(present) if all_rows else present)):
        b = int(best[l, r])
        lo, hi = max(0, b - half), min(grid - 1, b + half)
        loc[l, r, lo:hi + 1] = vals[l, r, lo - (b - half):hi - (b - half) + 1]
    if "exist" in win:
        ex = np.asarray(win["exist"].split(), dtype=np.float32).reshape(lanes, rows, 2)
    else:
        ex = np.empty((lanes, rows, 2), dtype=np.float32)
        ex[..., 0], ex[..., 1] = 5.0, -5.0
        ex[present] = (-5.0, 5.0)
    return np.concatenate([loc.reshape(-1), ex.reshape(-1)])


def item_logits(item: dict) -> np.ndarray | None:
    """Flat float32 logits of a raw json item: "logits_win" (infer --logits-run) or "logits_b64" (base64 of little-endian float32); None
    for an item with decoded points only."""
    if "logits_win" in item:
        return expand_logits(item["logits_win"])
    if "logits_b64" in item:
        return np.frombuffer(base64.b64decode(item["logits_b64"]), dtype="<f4").astype(np.float32)
    return None


def decode_item(item: dict, window: int, img_w: int, img_h: int, crop_top_frac: float, exist_margin: float = 0.0):
    """Lanes in bitmap pixels of a raw json item decoded again with `window` / `exist_margin` (as infer_frame); None when the item holds no
    logits. exist_margin > 0 needs the logits of every row (infer --logits-all) or full logits_b64."""
    if "logits_win" in item and window > int(item["logits_win"]["half"]):
        raise SystemExit(f"window {window} needs more cells than the stored logits_win (half {item['logits_win']['half']})")
    if exist_margin > 0 and "logits_win" in item and not item["logits_win"].get("all_rows"):
        raise SystemExit("exist_margin needs the logits of every row: run infer --logits-all")
    flat = item_logits(item)
    if flat is None:
        return None
    top, ch = app_crop(int(img_w), int(img_h), crop_top_frac)
    lanes = LM.decode_ufldv2({"logits": flat}, infer_grid({"logits": flat}), lanes=N_LANES, rows=N_ROWS, window=window,
                             exist_margin=exist_margin)
    return LM.map_to_bitmap(lanes, 0, top, int(img_w), ch)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def cmd_infer(a) -> dict:
    import cv2
    import onnxruntime as ort

    run, out = Path(a.run), Path(a.out)
    ctf = crop_top_of_run(run) if a.crop_top_frac is None else a.crop_top_frac
    items = read_results(run)
    if a.limit:
        items = items[: a.limit]
    sha = _sha256(Path(a.onnx))
    params = {"run": str(run), "clip": str(a.clip), "onnx": str(a.onnx), "onnx_sha256": sha, "crop_top_frac": ctf,
              "input": f"{IN_W}x{IN_H} BGR/255 NCHW, cv2 INTER_LINEAR crop from crop.top + round(270 ch / 590)", "runtime": f"onnxruntime {ort.__version__} CPU",
              "logits_run": bool(a.logits_run or a.logits_all), "logits_half": LOGITS_HALF if (a.logits_run or a.logits_all) else None,
              "logits_all_rows": bool(a.logits_all)}
    done: dict = {}
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        op = old.get("params", {})
        if op.get("onnx_sha256") != sha or abs(op.get("crop_top_frac", -1.0) - ctf) > 1e-9:
            raise SystemExit(f"{out} was made with another model / crop ({op.get('onnx_sha256')}, {op.get('crop_top_frac')}); use another --out")
        done = old.get("items", {})
        if op.get("logits_run") and not a.logits_run:       # keep the logits flag of earlier results of this file
            params["logits_run"], params["logits_half"] = True, op.get("logits_half")
    sess = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shp = inp.shape
    in_h, in_w = (int(shp[2]), int(shp[3])) if len(shp) == 4 and all(isinstance(v, int) for v in shp[2:]) else (IN_H, IN_W)

    def run_model(x):
        return {o.name: v for o, v in zip(sess.get_outputs(), sess.run(None, {inp.name: x}))}

    cap = cv2.VideoCapture(str(a.clip))
    if not cap.isOpened():
        raise SystemExit(f"cannot open clip {a.clip}")
    t0 = time.time()
    new = 0

    def save():
        _write_json(out, {"params": {**params, "frames_done": len(done)}, "items": done})

    try:
        for n, it in enumerate(items, 1):
            key = str(it["video_ms"])
            need_all = a.logits_all and not done.get(key, {}).get("logits_win", {}).get("all_rows")
            if key not in done or (a.logits_run and "logits_win" not in done[key]) or need_all:
                cap.set(cv2.CAP_PROP_POS_MSEC, float(it["video_ms"]))
                ok, frame = cap.read()
                if not ok:
                    raise SystemExit(f"cannot read frame at video_ms={it['video_ms']}")
                img = cv2.resize(frame, (it["img_w"], it["img_h"]), interpolation=cv2.INTER_LINEAR)
                lanes, outputs, g = infer_frame_ex(run_model, img, ctf, in_w, in_h)
                done[key] = {"img_w": it["img_w"], "img_h": it["img_h"], "lanes": encode_raw(lanes)}
                if a.logits_run or a.logits_all:
                    done[key]["logits_win"] = compact_logits(outputs, g, all_rows=a.logits_all)
                new += 1
            if n % PROGRESS_EVERY == 0:
                print(f"[infer] {n}/{len(items)} frames, {new} new, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
                save()
    finally:
        cap.release()
        save()
    return {"cmd": "infer", "lane_results": len(items), "done": len(done), "new": new, "logits_run": bool(a.logits_run), "out": str(out)}


# ---------------------------------------------------------------- simulate


def simulate(raw_path: Path, run_dir: Path, variant: str, out_dir: Path, crop_top_frac: float | None = None,
             window_min=(J3_FROM_MIN, J3_TO_MIN), allow_missing: bool = False, tracks_path: Path | None = None,
             vp_params: dict | None = None, vl_cal: dict | None = None, ld_params: dict | None = None,
             exist_margin: float | None = None) -> dict:
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant {variant!r}; known: {sorted(VARIANTS)}")
    raw = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    raw_items = raw["items"]
    ctf = crop_top_of_run(run_dir) if crop_top_frac is None else crop_top_frac
    results = read_results(run_dir)
    if not results:
        raise SystemExit(f"{run_dir}/lanes.csv has no lane result with a video_ms")
    missing = [r["video_ms"] for r in results if str(r["video_ms"]) not in raw_items]
    if missing and not allow_missing:
        raise SystemExit(f"{len(missing)} lane results have no raw lanes in {raw_path} (first video_ms {missing[:3]}); run infer, or pass --allow-missing")
    frame_ms = read_frame_ms(run_dir)
    w0, h0 = results[0]["img_w"], results[0]["img_h"]
    y_ref0 = y_ref_of(w0, h0, ctf)
    lo, hi = window_min[0] * 60000.0, window_min[1] * 60000.0

    var = VARIANTS[variant]()
    if vp_params is not None:
        if not hasattr(var, "set_vp_params"):
            raise SystemExit(f"--vp-params only applies to the VP variant, not {variant}")
        var.set_vp_params(vp_params)
    if ld_params is not None:
        if not hasattr(var, "set_ld_params"):
            raise SystemExit(f"--ld-params only applies to the LD variant, not {variant}")
        var.set_ld_params(ld_params)
    if vl_cal is not None:
        if not hasattr(var, "set_calibration"):
            raise SystemExit(f"--vl-cal only applies to the VP and VL variants, not {variant}")
        var.set_calibration(vl_cal)
    if exist_margin is not None:
        if not hasattr(var, "set_exist_margin"):
            raise SystemExit(f"--exist-margin only applies to the A1 / A1A2 variants, not {variant}")
        var.set_exist_margin(exist_margin)
    hud_decision = getattr(var, "decision_source", "last") == "hud"
    dwin = int(getattr(var, "decode_window", 1))
    emargin = float(getattr(var, "exist_margin", 0.0))
    sd = {"with_logits": 0, "without_logits": 0}
    tracks_file = Path(tracks_path) if tracks_path else Path(run_dir) / "tracks.csv"
    tracks = read_tracks(tracks_file)
    if getattr(var, "occlusion", False):
        if tracks is None:
            raise SystemExit(f"variant {variant} needs the detector boxes: {tracks_file} does not exist (pass --tracks)")
        var.boxes_at = tracks.boxes_at
    leads = None
    if getattr(var, "vp_filter", False):
        leads = read_leads(tracks_file)
        var.lead_at = leads.lead_at if leads is not None else None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    offline: list[dict] = []
    decision: list[dict] = []
    hud_series: list[tuple[float | None, float | None]] = []
    hud_frames_with_lanes = 0
    o_over = {"inside": 0, "points": 0, "frames": 0, "frames_with_boxes": 0}
    fi = 0
    with open(out_dir / "hud_lanes.jsonl", "w", encoding="utf-8") as hud_f:
        def emit(t: int) -> None:
            nonlocal hud_frames_with_lanes
            s = encode_lanes(var.hud_at(t))
            # VL: the record of a frame whose corridor is shown carries the virtual lines (frame_record); the metrics below use the real lanes
            rec = var.frame_record(t, s) if hasattr(var, "frame_record") else {"video_ms": t, "lanes": s}
            hud_f.write(json.dumps(rec) + "\n")
            arrs = parse_lanes(s)
            hud_series.append(ego_x(arrs, float(w0), y_ref0))
            hud_frames_with_lanes += bool(arrs)
            if tracks is not None and lo <= t <= hi:
                # O_over: the decision lanes of this frame against the real vehicle boxes of the nearest tracks.csv frame
                veh = vehicle_box_array(tracks.boxes_at(t))
                ins, tot = o_over_counts(arrs if hud_decision else (decision[-1]["lanes"] if decision else []), veh)
                o_over["inside"] += ins
                o_over["points"] += tot
                o_over["frames"] += 1
                o_over["frames_with_boxes"] += bool(len(veh))

        for r in results:
            while fi < len(frame_ms) and frame_ms[fi] < r["video_ms"]:
                emit(frame_ms[fi])
                fi += 1
            key = str(r["video_ms"])
            if key not in raw_items:
                continue
            w, h = r["img_w"], r["img_h"]
            top, ch = app_crop(w, h, ctf)
            raw_lanes = None
            if dwin != 1 or emargin > 0:
                # SD / A1: decode the stored logits again (wider window / exist margin); an item without logits keeps its decoded points
                raw_lanes = decode_item(raw_items[key], dwin, w, h, ctf, emargin)
                sd["with_logits" if raw_lanes is not None else "without_logits"] += 1
            if raw_lanes is None:
                raw_lanes = _lanes_to_lists(parse_lanes(raw_items[key]["lanes"]))
            lanes = var.on_result(raw_lanes, r["video_ms"], Crop(0, top, w, ch, w, h))
            if hud_decision:
                lanes = var.hud_at(r["video_ms"])      # lane_source=hud: the decision lanes are what the HUD draws at this frame time
            s = encode_lanes(lanes)
            offline.append({"video_ms": r["video_ms"], "img_w": w, "img_h": h, "lanes": s})
            decision.append({"video_ms": r["video_ms"], "img_w": w, "img_h": h, "lanes": parse_lanes(s)})
        while fi < len(frame_ms):
            emit(frame_ms[fi])
            fi += 1

    params = {"variant": variant, "raw": str(raw_path), "run": str(run_dir), "crop_top_frac": ctf, "y_ref_frac": Y_REF_FRAC,
              "j3_window_min": list(window_min), "jump_px": JUMP_PX, "j1_width": J1_WIDTH,
              "decision_source": "hud" if hud_decision else "last",
              "decode_window": dwin, "exist_margin": emargin, "hud_smooth": bool(getattr(var, "hud_smooth", False)),
              "grow_rate": float(getattr(getattr(var, "smoother", None), "grow_rate", float("nan"))),
              "row_filter": bool(getattr(var, "row_filter", False)), "row_filter_grid": LM.ROWFILTER_GRID,
              "occlusion": bool(getattr(var, "occlusion", False)),
              "vp_filter": bool(getattr(var, "vp_filter", False)),
              "virtual_fallback": bool(getattr(var, "virtual_fallback", False)),
              "vl_cal": ((vl_cal if vl_cal is not None else "geometry") if hasattr(var, "set_calibration") else None),
              "tracks": str(tracks_file) if tracks is not None else None,
              "o_over": {"step_px": O_OVER_STEP_PX, "window_min": list(window_min),
                         "classes": list(LM.OCC_VEHICLE_CLASSES), "min_conf": LM.OCC_MIN_CONF,
                         "boxes": "rows with predicted == 0 of the tracks.csv frame (distinct video_ms) nearest to the time"},
              "far_len_rows": FAR_LEN_ROWS,
              "timing": "result smoothed + pushed at its lanes.csv video_ms; frames see results with video_ms <= frame video_ms"}
    _write_json(out_dir / "offline_run.json", {"params": params, "items": offline})
    dm = decision_metrics(decision, frame_ms, ctf, window_min)
    j3_hud = j3_p90(frame_ms, hud_series, lo, hi)
    o_over_m = {"share": (o_over["inside"] / o_over["points"]) if tracks is not None and o_over["points"] else None,
                "inside": o_over["inside"], "points": o_over["points"], "frames": o_over["frames"],
                "frames_with_boxes": o_over["frames_with_boxes"]}
    metrics = {
        "params": params,
        "counts": {"lane_results": len(results), "results_simulated": len(offline), "results_missing_raw": len(missing),
                   "frames": len(frame_ms), "hud_frames": len(hud_series), "hud_frames_with_lanes": hud_frames_with_lanes,
                   "results_with_lanes": sum(1 for d in decision if len(d["lanes"])),
                   "frames_in_j3_window": sum(1 for t in frame_ms if lo <= t <= hi),
                   "tracks_frames": len(tracks.times) if tracks is not None else None},
        # with lane_source=hud the decision lanes of a frame are the HUD lanes of that frame
        "J1": dm["J1"], "J2": dm["J2"], "J3": j3_hud, "J3_decision": j3_hud if hud_decision else dm["J3_decision"],
        "stability": dm["stability"],
        "O_over": o_over_m, "far_len": far_len(decision, ctf),
    }
    if getattr(var, "cap_n", None):
        metrics["lane_gap"] = lane_gap_stats([r["video_ms"] for r in results], frame_ms, var.cap_n, (lo, hi))
        metrics["lane_gap"]["note"] = "phone gaps kept (cap not re-timed offline); gap_over_cap = gaps > cap_n frames, minutes in j3_window_min"
    if hasattr(var, "vp_summary"):
        metrics["vp"] = var.vp_summary()
        metrics["vp"]["lead_boxes"] = str(tracks_file) if leads is not None else None
        metrics["vp"]["lead_frames"] = len(leads.times) if leads is not None else None
    if hasattr(var, "vl_summary"):
        metrics["vl"] = var.vl_summary()
    if dwin != 1 or emargin > 0:
        n_with, n_without = sd["with_logits"], sd["without_logits"]
        replayable = n_with > 0 and n_without == 0
        if replayable:
            note = f"window {dwin} decoded again from the stored logits of every simulated lane result"
        elif n_with == 0:
            note = (f"SD cannot be replayed from {raw_path}: its items hold decoded points only (no logits_win / logits_b64), so no window-{dwin} "
                    "decode was run and the lanes are those of window 1 (= the v2 result); recompute them with lane_replay.py infer --logits-run")
        else:
            note = (f"SD only partly replayed from {raw_path}: {n_without} of {n_with + n_without} lane results have no logits and keep their "
                    "window-1 points; recompute them with lane_replay.py infer --logits-run")
        metrics["sd"] = {"window": dwin, "replayable": replayable, "results_with_logits": n_with, "results_without_logits": n_without,
                         "note": note}
    _write_json(out_dir / "metrics.json", metrics)
    s = {"cmd": "simulate", "variant": variant, "results": len(offline), "frames": len(frame_ms), "J1": metrics["J1"],
         "J2": metrics["J2"], "J3_p90": metrics["J3"]["p90"], "O_over": o_over_m["share"], "far_len": metrics["far_len"]["median"],
         "out": str(out_dir)}
    if "lane_gap" in metrics:
        s["gap_over_cap"] = metrics["lane_gap"]["gap_over_cap"]
    if "sd" in metrics:
        s["sd_replayable"] = metrics["sd"]["replayable"]
    if "vp" in metrics:
        s["vp_reasons"] = metrics["vp"]["reasons"]
    if "vl" in metrics:
        s["vl_frames_virtual"] = metrics["vl"]["frames_virtual"]
        s["vl_onsets"] = metrics["vl"]["onsets"]
    return s


# ---------------------------------------------------------------- compare-phone


def _rel(sim, phone, tol: float) -> dict:
    if sim is None or phone is None:
        return {"sim": sim, "phone": phone, "rel_diff": None, "within_tol": None}
    if phone == 0:
        return {"sim": sim, "phone": phone, "rel_diff": None, "within_tol": bool(sim == 0)}
    rel = (sim - phone) / abs(phone)
    return {"sim": sim, "phone": phone, "rel_diff": rel, "within_tol": bool(abs(rel) <= tol)}


def compare_phone(sim_dir: Path, run_dir: Path, tol: float = REL_TOL, out: Path | None = None) -> dict:
    sim = json.loads((Path(sim_dir) / "metrics.json").read_text(encoding="utf-8"))
    sp = sim["params"]
    ctf = sp["crop_top_frac"]
    window = tuple(sp["j3_window_min"])
    pm = decision_metrics(read_results(run_dir), read_frame_ms(run_dir), ctf, window)
    rows = {
        "J1": _rel(sim["J1"], pm["J1"], tol),
        "J2_left": _rel(sim["J2"]["left"], pm["J2"]["left"], tol),
        "J2_right": _rel(sim["J2"]["right"], pm["J2"]["right"], tol),
        "J2_mean": _rel(sim["J2"]["mean"], pm["J2"]["mean"], tol),
        "J3_decision_p90": _rel(sim["J3_decision"]["p90"], pm["J3_decision"]["p90"], tol),
    }
    checked = [v["within_tol"] for k, v in rows.items() if k != "J2_mean" and v["within_tol"] is not None]
    res = {"params": {"sim": str(sim_dir), "run": str(run_dir), "rel_tol": tol, "crop_top_frac": ctf, "j3_window_min": list(window),
                      "variant": sp["variant"],
                      "note": "phone J3 uses lanes.csv held between results (no HUD log), compared with the simulation's J3_decision"},
           "metrics": rows, "phone": {"J1": pm["J1"], "J2": pm["J2"], "J3_decision": pm["J3_decision"], "stability": pm["stability"]},
           "sim_J3_hud_p90": sim["J3"]["p90"], "metrics_compared": len(checked), "pass": bool(checked) and all(checked)}
    _write_json(Path(out) if out else Path(sim_dir) / "compare_phone.json", res)
    return {"cmd": "compare-phone", "pass": res["pass"], "rel_diff": {k: v["rel_diff"] for k, v in rows.items()},
            "within_tol": {k: v["within_tol"] for k, v in rows.items()}, "out": str(out or Path(sim_dir) / "compare_phone.json")}


# ---------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("infer", help="student ONNX on the clip frames of a run's lanes.csv -> raw lanes json (resumable)")
    p.add_argument("--run", required=True, help="phone run dir (lanes.csv, run.json / headless.json)")
    p.add_argument("--clip", required=True)
    p.add_argument("--onnx", required=True, help="student QDQ onnx (ORT CPU)")
    p.add_argument("--out", required=True, help="raw lanes json")
    p.add_argument("--crop-top-frac", type=float, default=None, help="default: run.json / headless.json value, else 0.17")
    p.add_argument("--limit", type=int, default=0, help="smoke: first N lane results only")
    p.add_argument("--logits-all", action="store_true",
                   help="amendment 11 A1: store the loc cells (argmax +- 3) of EVERY row and the exact exist logits (lane_exist_margin replay)")
    p.add_argument("--logits-run", action="store_true",
                   help="also store the logits (argmax +- 3 cells of the present rows, items[*].logits_win) of every lane result, so SD2 / SD3 "
                        "can be replayed; results already in --out without them are computed again")
    p = sub.add_parser("simulate", help="replay the app lane path on raw lanes at the run's lane / frame times")
    p.add_argument("--raw", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--variant", default="v2", choices=sorted(VARIANTS))
    p.add_argument("--out", required=True, help="output dir")
    p.add_argument("--crop-top-frac", type=float, default=None)
    p.add_argument("--j3-from-min", type=float, default=J3_FROM_MIN)
    p.add_argument("--j3-to-min", type=float, default=J3_TO_MIN)
    p.add_argument("--allow-missing", action="store_true", help="skip lane results without raw lanes (counted in metrics.json)")
    p.add_argument("--tracks", default=None, help="tracks.csv of the run (boxes of O1 / C1O1 and O_over, lead box of VP); default <run>/tracks.csv")
    p.add_argument("--vp-params", default=None, metavar="TOLVP,TOLJ,MINW,MAXW",
                   help="VP / VL variants: plausibility constants tol_vp_px,tol_j_px,min_width_ratio,max_width_ratio (default 60,6,0.9,2.6)")
    p.add_argument("--vl-cal", default=None, metavar="JSON|FILE",
                   help="VP / VL variants: virtual-lane calibration {vp_x, vp_y, x_left, x_right, image_w, image_h, created} (JSON text or a "
                        "file): fixed VP + calibrated corridor, scaled to the image size; default: VP estimate + car-width geometry")
    p.add_argument("--ld-params", default=None, metavar="TAU,TOLR",
                   help="LD variant (amendment 8 B): EMA time constant ms, max lane RMS px or 'none' (default 100,none)")
    p.add_argument("--exist-margin", type=float, default=None, metavar="TAU",
                   help="A1 / A1A2 variants (amendment 11): lane_exist_margin tau (default 1.0); needs a raw json from infer --logits-all")
    p = sub.add_parser("compare-phone", help="J1 / J2 / J3 of the phone lanes.csv vs the simulation")
    p.add_argument("--sim", required=True, help="simulate output dir")
    p.add_argument("--run", required=True)
    p.add_argument("--tol", type=float, default=REL_TOL, help="max relative difference (amendment 4 baseline check: 0.10)")
    p.add_argument("--out", default=None, help="default: <sim>/compare_phone.json")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "infer":
        s = cmd_infer(a)
    elif a.cmd == "simulate":
        s = simulate(Path(a.raw), Path(a.run), a.variant, Path(a.out), a.crop_top_frac, (a.j3_from_min, a.j3_to_min), a.allow_missing,
                     Path(a.tracks) if a.tracks else None, parse_vp_params(a.vp_params) if a.vp_params else None,
                     parse_vl_cal(a.vl_cal) if a.vl_cal else None, parse_ld_params(a.ld_params) if a.ld_params else None,
                     a.exist_margin)
    else:
        s = compare_phone(Path(a.sim), Path(a.run), a.tol, Path(a.out) if a.out else None)
    print(json.dumps(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
