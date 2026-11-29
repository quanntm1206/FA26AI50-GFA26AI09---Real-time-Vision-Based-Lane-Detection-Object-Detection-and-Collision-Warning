"""Per-frame ego-lane agreement (G3) between the phone lanes (lanes.csv) and the CLRNet reference on the same video frames.

For every lane result of the run the clip frame at video_ms is resized to the bitmap the phone lane model saw (img_w x img_h),
CLRNet-R18 (PC, onnx) is run on it with the phone crop, and the ego pair (nearest lane left / right of the image centre at
y_ref = crop_top + 0.85 * crop_h) is compared: a side agrees when the mean |dx| over the shared rows (every 10 px up from
y_ref) is <= 0.04 * img_w; both missing agrees, one missing disagrees. A frame agrees when both sides agree.

  PYTHONPATH=<main repo>/src python scripts/phone/score_g3_frame.py --run RUN_DIR --clip CLIP.mp4 --clrnet clrnet-r18.onnx
         --crop-top-frac 0.17 --out OUT.json [--ref-cache REF.json]
  ... --offline-run OFFLINE.json instead of --run scores the PC baseline: {"items":[{"video_ms":int,"img_w":int,"img_h":int,
      "lanes":"x:y;x:y|x:y;x:y"}]}

PYTHONPATH must contain <repo>/src (adas_baselines.lane.rv3.clrnet_decode; needs numpy, cv2, onnxruntime, no torch). The crop is the
app CropSpec (CULane aspect 1640/590 from the top fraction, as AdasPipeline.runLaneModel). --ref-cache is a json
file {key: lanes string}; the reference is only recomputed for keys (video_ms, size, crop top) it does not have yet.
Lane encoding as in lanes.csv: image pixels, `x:y` points joined by `;`, lanes joined by `|`.

G4 (amendment_5.metrics.G4, added to the output, every G3 key stays as it was): for each scored frame and each ego side present in both the
run and the CLRNet reference, the mean |dx| (px of the run's image) over the shared rows (every 10 px up from y_ref, as G3), EXCLUDING the
rows where the run lane point lies inside a vehicle box (car / truck / bus / motorcycle, conf >= 0.3, predicted == 0) of the tracks.csv
frame nearest to the lane result (a tie goes to the earlier frame). --tracks defaults to <run>/tracks.csv when it exists; with --offline-run
pass --tracks explicitly; without tracks nothing is excluded (params.g4_tracks = null). A side with no row left has no value. Output keys:
g4_mean_px, g4_p50_px, g4_p90_px (mean / median / 90th percentile, numpy linear, over the per-(frame, side) values), g4_frames (frames with
at least one side value), g4_sides (number of values), g4_excluded_rows (shared rows dropped, all frames).
--hud-jsonl FILE (lane_replay hud_lanes.jsonl: one {"video_ms", "lanes"} per HUD frame) scores the HUD lanes of every HUD frame against the
reference of the lane result nearest in time (same G4 rule with the tracks frame nearest to the HUD frame, plus the G3 agreement), and
records the |time offset| p50 / p95 between the HUD frame and that lane result: output key "hud".

  ... --run RUN_DIR --clip CLIP.mp4 --clrnet clrnet-r18.onnx --crop-top-frac 0.17 --ref-cache D:/FA26AI71_d4/out/lane_a4/g3_ref_cache.json
      --tracks RUN_DIR/tracks.csv --hud-jsonl D:/FA26AI71_d4/out/lane_a4/sim_v2/hud_lanes.jsonl --out D:/FA26AI71_d4/out/lane_a4/g4_f15_r1.json

NL / JA / OV (amendment_6.metrics, added to the output and to the "hud" block, every G3 / G4 key stays as it was):
  NL  nl_rate = nl_frames / scored frames; nl_frames = frames where the CLRNet reference has no ego pair (neither side) and the run draws
      at least one ego side; ref_empty_frames = frames where the reference has no ego pair (whatever the run draws).
  JA  for every drawn lane (all lanes of the run, ego or not) with >= 5 points, the RMS residual (px) of a least-squares quadratic x(y);
      ja_p50_px / ja_p90_px (numpy linear percentile) over those lanes of all frames, ja_lanes = their number; ja_adj_p90_px / ja_adj_lanes
      = the same for the lanes that are not the ego pair of their frame (identity, as ego_pair picks them at y_ref).
  OV  the lead box = the is_lead == 1 row of the tracks.csv frame nearest to the lane result (HUD frame for --hud-jsonl; any row, predicted
      or not; a tie goes to the earlier frame). Of the points of the drawn ego pair (all points of both ego lanes) ov_points have y < the
      box bottom edge y2 (image y grows downwards, so the point is above the edge) and x1 - 0.1 * bw <= x <= x2 + 0.1 * bw (the x-range
      widened by 10 % of the box width on each side); ov_rate = ov_points / ego_points, both summed over the frames that have a lead.
      A frame without a lead (or without --tracks) is not counted; ov_frames = frames counted; no frame counted -> ov_rate null.
--window-min A,B (default 0,1e9) scores only the lane results (and HUD frames) with A * 60000 <= video_ms < B * 60000, i.e. clip minutes
A-B (design window 0,5; scoring window 5,15); params.window_min records it.

  ... --run RUN_DIR --clip CLIP.mp4 --clrnet clrnet-r18.onnx --crop-top-frac 0.17 --tracks RUN_DIR/tracks.csv --window-min 5,15
      --out D:/FA26AI71_d4/out/lane_a4/nl_ja_ov_f15_r1.json

Outputs are JSON (indent 1) with a "params" block; stdout gets one JSON summary line.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import sys
from pathlib import Path

import numpy as np

Y_REF_FRAC = 0.85
TOL_FRAC = 0.04
STEP = 10
VEHICLE_CLASSES = ("car", "truck", "bus", "motorcycle")   # class names as tracks.csv writes them
VEHICLE_MIN_CONF = 0.3
JA_MIN_POINTS = 5            # amendment_6 JA: lanes with fewer points are not scored
OV_WIDEN = 0.10              # amendment_6 OV: lead box x-range widened by this share of the box width on each side
DEFAULT_WINDOW_MIN = (0.0, 1e9)


def parse_lanes(s: str) -> list[np.ndarray]:
    """'x:y;x:y|x:y;x:y' -> list of (N, 2) float arrays, each sorted by y descending; '' -> []."""
    s = (s or "").strip()
    if not s:
        return []
    out = []
    for lane in s.split("|"):
        pts = [tuple(float(v) for v in p.split(":")) for p in lane.split(";") if p.strip()]
        if not pts:
            continue
        a = np.array(pts, dtype=float).reshape(-1, 2)
        out.append(a[np.argsort(-a[:, 1], kind="stable")])
    return out


def encode_lanes(lanes) -> str:
    return "|".join(";".join(f"{x:.1f}:{y:.1f}" for x, y in np.asarray(ln).reshape(-1, 2)) for ln in lanes)


def x_at(lane: np.ndarray, y: float) -> float | None:
    """Linear interpolation of x at y inside the lane's y range, else None."""
    lane = np.asarray(lane, dtype=float).reshape(-1, 2)
    if len(lane) == 0:
        return None
    ys = lane[:, 1]
    if y < ys.min() or y > ys.max():
        return None
    order = np.argsort(ys, kind="stable")
    return float(np.interp(y, ys[order], lane[order, 0]))


def ego_pair(lanes, w: float, y_ref: float):
    """(left, right): among lanes with an x at y_ref, left = largest x < w/2, right = smallest x >= w/2 (None when absent)."""
    left = right = None
    xl = xr = None
    for ln in lanes:
        x = x_at(ln, y_ref)
        if x is None:
            continue
        if x < w / 2.0:
            if xl is None or x > xl:
                left, xl = ln, x
        elif xr is None or x < xr:
            right, xr = ln, x
    return left, right


def side_agree(a, b, y_ref: float, tol_px: float, step: int = STEP) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    a = np.asarray(a, dtype=float).reshape(-1, 2)
    b = np.asarray(b, dtype=float).reshape(-1, 2)
    if len(a) == 0 or len(b) == 0:
        return False
    y_min = max(a[:, 1].min(), b[:, 1].min())
    d = []
    y = float(y_ref)
    while y >= y_min:
        xa, xb = x_at(a, y), x_at(b, y)
        if xa is not None and xb is not None:
            d.append(abs(xa - xb))
        y -= step
    return bool(d) and float(np.mean(d)) <= tol_px


def frame_agree(run_lanes, ref_lanes, w: float, h: float, crop_top: float, crop_h: float) -> dict:
    y_ref = crop_top + Y_REF_FRAC * crop_h
    tol = TOL_FRAC * w
    rl, rr = ego_pair(run_lanes, w, y_ref)
    fl, fr = ego_pair(ref_lanes, w, y_ref)
    left = side_agree(rl, fl, y_ref, tol)
    right = side_agree(rr, fr, y_ref, tol)
    return {"left": left, "right": right, "agree": left and right}


def app_crop(w: int, h: int, top_frac: float) -> tuple[int, int]:
    """com.fa26ai71.adas.teach.CropSpec: crop height = min(h, int(w / (1640/590))), top = clamp(int(top_frac * h), 0, h - ch)."""
    ch = min(h, int(w / (1640.0 / 590.0)))
    return min(max(int(top_frac * h), 0), h - ch), ch


def summarize(rows) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0, "agree_rate": None, "left_rate": None, "right_rate": None}
    left = sum(bool(r["left"]) for r in rows)
    right = sum(bool(r["right"]) for r in rows)
    both = sum(bool(r["left"]) and bool(r["right"]) for r in rows)
    return {"n": n, "agree_rate": both / n, "left_rate": left / n, "right_rate": right / n}


def read_run_items(run_dir: Path) -> list[dict]:
    items = []
    with open(run_dir / "lanes.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["video_ms"] == "":
                continue
            items.append({"seq": int(r["seq"]), "video_ms": int(r["video_ms"]), "img_w": int(r["img_w"]),
                          "img_h": int(r["img_h"]), "lanes": r["lanes"]})
    return items


def read_offline_items(path: Path) -> list[dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return [{"seq": i, "video_ms": int(it["video_ms"]), "img_w": int(it["img_w"]), "img_h": int(it["img_h"]),
             "lanes": it["lanes"]} for i, it in enumerate(d["items"])]


# ---------------------------------------------------------------- G4: mean |dx| to the CLRNet curve, vehicle-box rows excluded


class RunBoxes:
    """The real detector boxes of a run's tracks.csv: rows with predicted == 0 grouped by video_ms (one frame per distinct video_ms).
    A box is (x1, y1, x2, y2, conf, cls). vehicle_boxes_at(t_ms) = the (m, 4) array of the vehicle boxes (class car / truck / bus /
    motorcycle, conf >= 0.3) of the frame nearest to t_ms (a tie goes to the earlier frame; frames without a real row do not exist)."""

    def __init__(self, frames: dict):
        self.frames = {int(k): list(v) for k, v in frames.items()}
        self.times = sorted(self.frames)

    def nearest_time(self, t_ms: float) -> int | None:
        if not self.times:
            return None
        i = bisect.bisect_left(self.times, t_ms)
        cands = self.times[max(i - 1, 0):i + 1]
        return min(cands, key=lambda c: (abs(c - t_ms), c))

    def vehicle_boxes_at(self, t_ms: float) -> np.ndarray:
        t = self.nearest_time(t_ms)
        rows = [] if t is None else self.frames[t]
        keep = [(b[0], b[1], b[2], b[3]) for b in rows if b[5] in VEHICLE_CLASSES and b[4] >= VEHICLE_MIN_CONF]
        return np.asarray(keep, dtype=float).reshape(-1, 4)


def read_run_boxes(path) -> RunBoxes | None:
    """tracks.csv -> RunBoxes (predicted == 0 rows with a video_ms); None when the file does not exist."""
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
    return RunBoxes(frames)


def inside_boxes(x: float, y: float, boxes) -> bool:
    """x1 <= x <= x2 and y1 <= y <= y2 for any box of the (m, 4) array (None / empty -> False)."""
    if boxes is None or len(boxes) == 0:
        return False
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return bool(((x >= b[:, 0]) & (x <= b[:, 2]) & (y >= b[:, 1]) & (y <= b[:, 3])).any())


def g4_side(run_lane, ref_lane, y_ref: float, boxes=None, step: int = STEP) -> tuple[float | None, int, int]:
    """(mean |dx|, rows used, rows excluded) of one ego side. Rows = the G3 rows (every `step` px up from y_ref while both lanes have an x);
    a row whose run lane point lies inside a vehicle box is excluded. None as the mean when a lane is missing or no row is left."""
    if run_lane is None or ref_lane is None:
        return None, 0, 0
    a = np.asarray(run_lane, dtype=float).reshape(-1, 2)
    b = np.asarray(ref_lane, dtype=float).reshape(-1, 2)
    if len(a) == 0 or len(b) == 0:
        return None, 0, 0
    y_min = max(a[:, 1].min(), b[:, 1].min())
    d: list[float] = []
    excluded = 0
    y = float(y_ref)
    while y >= y_min:
        xa, xb = x_at(a, y), x_at(b, y)
        if xa is not None and xb is not None:
            if inside_boxes(xa, y, boxes):
                excluded += 1
            else:
                d.append(abs(xa - xb))
        y -= step
    return (float(np.mean(d)) if d else None), len(d), excluded


def frame_g4(run_lanes, ref_lanes, w: float, crop_top: float, crop_h: float, boxes=None) -> dict:
    """G4 of one frame: {"left": px | None, "right": px | None, "excluded": rows}. Sides absent in the run or the reference have no value."""
    y_ref = crop_top + Y_REF_FRAC * crop_h
    rl, rr = ego_pair(run_lanes, w, y_ref)
    fl, fr = ego_pair(ref_lanes, w, y_ref)
    lv, _, le = g4_side(rl, fl, y_ref, boxes)
    rv, _, re_ = g4_side(rr, fr, y_ref, boxes)
    return {"left": lv, "right": rv, "excluded": le + re_}


def g4_stats(g4_rows) -> dict:
    """g4_* keys from per-frame frame_g4 dicts: the values are the per-(frame, side) means; g4_frames = frames with >= 1 value."""
    vals, frames, excluded = [], 0, 0
    for g in g4_rows:
        v = [x for x in (g["left"], g["right"]) if x is not None]
        vals += v
        frames += bool(v)
        excluded += int(g["excluded"])
    arr = np.asarray(vals, dtype=float)
    return {"g4_mean_px": float(arr.mean()) if len(arr) else None,
            "g4_p50_px": float(np.percentile(arr, 50)) if len(arr) else None,
            "g4_p90_px": float(np.percentile(arr, 90)) if len(arr) else None,
            "g4_frames": frames, "g4_sides": len(vals), "g4_excluded_rows": excluded}


# ---------------------------------------------------------------- amendment_6: NL / JA / OV, window


class LeadBoxes:
    """The lead box of a run's tracks.csv per frame (one frame per distinct video_ms): the first is_lead == 1 row (x1, y1, x2, y2), or None
    for a frame without a lead. lead_at(t_ms) = the lead box of the frame nearest to t_ms (a tie goes to the earlier frame); None when
    that frame has no lead or there is no frame."""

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


def read_lead_boxes(path) -> LeadBoxes | None:
    """tracks.csv -> LeadBoxes (every row with a video_ms defines a frame; is_lead == 1 rows give its lead box); None when the file
    does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    frames: dict[int, tuple | None] = {}
    need = ("video_ms", "is_lead", "x1", "y1", "x2", "y2")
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
            if frames[t] is None and r["is_lead"] != "" and int(float(r["is_lead"])) == 1:
                frames[t] = (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))
    return LeadBoxes(frames)


def lane_ja(lane, min_points: int = JA_MIN_POINTS) -> float | None:
    """RMS residual (px of x) of a least-squares quadratic x(y) through the lane points; None for a lane with fewer than min_points points."""
    a = np.asarray(lane, dtype=float).reshape(-1, 2)
    if len(a) < min_points:
        return None
    x, y = a[:, 0], a[:, 1]
    span = float(np.ptp(y))
    ys = (y - y.mean()) / (span if span > 0 else 1.0)          # conditioning only; the residual is in x pixels
    v = np.vander(ys, 3)
    coef = np.linalg.lstsq(v, x, rcond=None)[0]
    return float(np.sqrt(np.mean((x - v @ coef) ** 2)))


def ego_over_lead(ego_lanes, lead_box, widen: float = OV_WIDEN) -> tuple[int, int]:
    """(points above the lead box, points) over the points of the given ego lanes (None entries skipped): above = y < box bottom edge y2
    and x within [x1 - widen * bw, x2 + widen * bw]."""
    x1, _, x2, y2 = lead_box
    bw = x2 - x1
    lo, hi = x1 - widen * bw, x2 + widen * bw
    over = total = 0
    for ln in ego_lanes:
        if ln is None:
            continue
        a = np.asarray(ln, dtype=float).reshape(-1, 2)
        total += len(a)
        over += int(((a[:, 1] < y2) & (a[:, 0] >= lo) & (a[:, 0] <= hi)).sum())
    return over, total


def frame_extra(run_lanes, ref_lanes, w: float, crop_top: float, crop_h: float, lead_box=None) -> dict:
    """NL / JA / OV inputs of one frame: {"nl": bool, "ref_empty": bool, "ja": [(rms, is_ego)], "ov": (over, points) | None}.
    ov is None when lead_box is None (the frame is not counted for OV)."""
    y_ref = crop_top + Y_REF_FRAC * crop_h
    rl, rr = ego_pair(run_lanes, w, y_ref)
    fl, fr = ego_pair(ref_lanes, w, y_ref)
    ref_empty = fl is None and fr is None
    ja = []
    for ln in run_lanes:
        v = lane_ja(ln)
        if v is not None:
            ja.append((v, ln is rl or ln is rr))
    return {"nl": bool(ref_empty and (rl is not None or rr is not None)), "ref_empty": bool(ref_empty), "ja": ja,
            "ov": None if lead_box is None else ego_over_lead((rl, rr), lead_box)}


def _pct(vals, q):
    return float(np.percentile(np.asarray(vals, dtype=float), q)) if len(vals) else None


def extra_stats(frames) -> dict:
    """nl_* / ja_* / ov_* keys from per-frame frame_extra dicts (all scored frames)."""
    n = len(frames)
    nl = sum(f["nl"] for f in frames)
    ja = [v for f in frames for v, _ in f["ja"]]
    adj = [v for f in frames for v, ego in f["ja"] if not ego]
    ov = [f["ov"] for f in frames if f["ov"] is not None]
    over, pts = sum(o[0] for o in ov), sum(o[1] for o in ov)
    return {"nl_rate": nl / n if n else None, "nl_frames": int(nl),
            "ref_empty_frames": int(sum(f["ref_empty"] for f in frames)),
            "ja_p50_px": _pct(ja, 50), "ja_p90_px": _pct(ja, 90), "ja_lanes": len(ja),
            "ja_adj_p90_px": _pct(adj, 90), "ja_adj_lanes": len(adj),
            "ov_rate": over / pts if pts else None, "ov_points": over, "ego_points": pts, "ov_frames": len(ov)}


def parse_window_min(s: str) -> tuple[float, float]:
    """'a,b' -> (a, b) clip minutes with 0 <= a < b."""
    try:
        a, b = (float(v) for v in str(s).split(","))
    except ValueError:
        raise SystemExit(f"--window-min expects 'a,b' (clip minutes), got {s!r}")
    if not (0 <= a < b):
        raise SystemExit(f"--window-min needs 0 <= a < b, got {s!r}")
    return a, b


def in_window(video_ms: float, window_min=DEFAULT_WINDOW_MIN) -> bool:
    return window_min[0] * 60000.0 <= video_ms < window_min[1] * 60000.0


def filter_window(records, window_min=DEFAULT_WINDOW_MIN) -> list[dict]:
    """The records (dicts with video_ms) inside the window, order kept."""
    return [r for r in records if in_window(r["video_ms"], window_min)]


def score_extra(items, refs, lead: LeadBoxes | None, crop_top_frac: float) -> list[dict]:
    """frame_extra of the lane results `items` against `refs`; the lead box is the one of the tracks frame nearest to each result."""
    out = []
    for it, ref in zip(items, refs):
        w, h = it["img_w"], it["img_h"]
        top, ch = app_crop(w, h, crop_top_frac)
        run_lanes = parse_lanes(it["lanes"]) if isinstance(it["lanes"], str) else it["lanes"]
        box = lead.lead_at(it["video_ms"]) if lead is not None else None
        out.append(frame_extra(run_lanes, ref, w, top, ch, box))
    return out


def score_items(items, refs, run_boxes: RunBoxes | None, crop_top_frac: float) -> tuple[list[dict], list[dict]]:
    """(G3 rows, G4 per-frame dicts) of the lane results `items` against `refs` (one list of reference lanes per item)."""
    rows, g4 = [], []
    for it, ref in zip(items, refs):
        w, h = it["img_w"], it["img_h"]
        top, ch = app_crop(w, h, crop_top_frac)
        run_lanes = parse_lanes(it["lanes"]) if isinstance(it["lanes"], str) else it["lanes"]
        ag = frame_agree(run_lanes, ref, w, h, top, ch)
        rows.append({"seq": it["seq"], "video_ms": it["video_ms"], "left": ag["left"], "right": ag["right"]})
        boxes = run_boxes.vehicle_boxes_at(it["video_ms"]) if run_boxes is not None else None
        g4.append(frame_g4(run_lanes, ref, w, top, ch, boxes))
    return rows, g4


def read_hud_jsonl(path) -> list[dict]:
    """hud_lanes.jsonl ({"video_ms", "lanes"} per line, lanes in the lanes.csv encoding) -> [{"video_ms", "lanes"}] ascending."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append({"video_ms": int(d["video_ms"]), "lanes": d["lanes"]})
    out.sort(key=lambda r: r["video_ms"])
    return out


def score_hud(hud_frames, items, refs, run_boxes: RunBoxes | None, crop_top_frac: float, lead: LeadBoxes | None = None) -> dict:
    """G4 + G3 agreement of the HUD lanes of every HUD frame against the reference of the lane result nearest in time (a tie goes to
    the earlier result); the |time offset| p50 / p95 (ms) between the HUD frame and that result. Needs `items` / `refs` (aligned).
    Also the NL / JA / OV keys of the HUD lanes (lead box of the tracks frame nearest to the HUD frame)."""
    order = sorted(range(len(items)), key=lambda i: (items[i]["video_ms"], i))
    times = [items[i]["video_ms"] for i in order]
    rows, g4, offs, extra = [], [], [], []
    for hf in hud_frames:
        if not times:
            break
        t = hf["video_ms"]
        k = bisect.bisect_left(times, t)
        cands = range(max(k - 1, 0), min(k + 1, len(times)))
        j = min(cands, key=lambda c: (abs(times[c] - t), times[c]))
        it, ref = items[order[j]], refs[order[j]]
        w, h = it["img_w"], it["img_h"]
        top, ch = app_crop(w, h, crop_top_frac)
        lanes = parse_lanes(hf["lanes"])
        ag = frame_agree(lanes, ref, w, h, top, ch)
        rows.append({"left": ag["left"], "right": ag["right"]})
        boxes = run_boxes.vehicle_boxes_at(t) if run_boxes is not None else None
        g4.append(frame_g4(lanes, ref, w, top, ch, boxes))
        extra.append(frame_extra(lanes, ref, w, top, ch, lead.lead_at(t) if lead is not None else None))
        offs.append(abs(times[j] - t))
    arr = np.asarray(offs, dtype=float)
    return {"n": len(rows), **summarize(rows), **g4_stats(g4), **extra_stats(extra),
            "time_offset_ms_p50": float(np.percentile(arr, 50)) if len(arr) else None,
            "time_offset_ms_p95": float(np.percentile(arr, 95)) if len(arr) else None}


def clrnet_lanes(sess, img, top: int, ch: int):
    """CLRNet-R18 lanes (bitmap pixels) of `img` with the app crop (top, ch). = scripts/lane/phone_pipeline_pc.clrnet_lanes (not imported:
    that module pulls torch): CULane-aspect crop, lower 320/590. Needs cv2 + <repo>/src on PYTHONPATH (numpy decode)."""
    import cv2
    from adas_baselines.lane.rv3 import clrnet_decode as CD   # numpy only
    c0 = top + int(round(CD.CUT * ch / CD.ORI_H))
    x = cv2.resize(img[c0:top + ch], (800, 320), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    pred = sess.run(None, {"images": x.transpose(2, 0, 1)[None]})[0][0]
    W = img.shape[1]
    return [np.stack([ln[:, 0] * W / CD.ORI_W, top + ln[:, 1] * ch / CD.ORI_H], 1) for ln in CD.decode(pred)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="run directory with lanes.csv")
    src.add_argument("--offline-run", help="json of lanes per video_ms (PC baseline)")
    ap.add_argument("--clip", required=True); ap.add_argument("--clrnet", required=True)
    ap.add_argument("--crop-top-frac", type=float, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ref-cache")
    ap.add_argument("--tracks", help="tracks.csv for the G4 vehicle-box exclusion (default <run>/tracks.csv; pass it with --offline-run)")
    ap.add_argument("--hud-jsonl", help="hud_lanes.jsonl (lane_replay): score the HUD lanes per HUD frame")
    ap.add_argument("--window-min", default="0,1e9", help="a,b: score only clip minutes a-b by video_ms (default 0,1e9)")
    a = ap.parse_args(argv)
    window = parse_window_min(a.window_min)

    import cv2
    import onnxruntime as ort
    from adas_baselines.lane.rv3 import clrnet_decode  # noqa: F401  (fail early when <repo>/src is not on PYTHONPATH)

    items = filter_window(read_run_items(Path(a.run)) if a.run else read_offline_items(Path(a.offline_run)), window)
    tracks_path = Path(a.tracks) if a.tracks else (Path(a.run) / "tracks.csv" if a.run else None)
    run_boxes = read_run_boxes(tracks_path) if tracks_path is not None else None
    if a.tracks and run_boxes is None:
        raise SystemExit(f"--tracks {a.tracks} does not exist")
    lead = read_lead_boxes(tracks_path) if run_boxes is not None else None
    cache_path = Path(a.ref_cache) if a.ref_cache else None
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path and cache_path.exists() else {}
    sess = ort.InferenceSession(a.clrnet, providers=["CPUExecutionProvider"])
    cap = cv2.VideoCapture(a.clip)
    if not cap.isOpened():
        raise SystemExit(f"cannot open clip {a.clip}")
    refs = []
    for it in items:
        w, h = it["img_w"], it["img_h"]
        top, ch = app_crop(w, h, a.crop_top_frac)
        key = f"{it['video_ms']}:{w}x{h}:{top}"
        if key not in cache:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(it["video_ms"]))
            ok, frame = cap.read()
            if not ok:
                raise SystemExit(f"cannot read frame at video_ms={it['video_ms']}")
            img = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
            cache[key] = encode_lanes(clrnet_lanes(sess, img, top, ch))
        refs.append(parse_lanes(cache[key]))
    cap.release()
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    rows, g4_rows = score_items(items, refs, run_boxes, a.crop_top_frac)
    s = summarize(rows)
    g4 = g4_stats(g4_rows)
    extra = extra_stats(score_extra(items, refs, lead, a.crop_top_frac))
    out = {"run": a.run or a.offline_run, "clip": a.clip, **s, **g4, **extra,
           "params": {"y_ref_frac": Y_REF_FRAC, "tol_frac_w": TOL_FRAC, "step": STEP, "crop_top_frac": a.crop_top_frac,
                      "g4_tracks": str(tracks_path) if run_boxes is not None else None,
                      "g4_exclusion": run_boxes is not None, "g4_vehicle_classes": list(VEHICLE_CLASSES),
                      "g4_min_conf": VEHICLE_MIN_CONF, "hud_jsonl": a.hud_jsonl,
                      "window_min": list(window), "ja_min_points": JA_MIN_POINTS, "ov_widen": OV_WIDEN,
                      "ov_lead_tracks": str(tracks_path) if lead is not None else None},
           "rows": rows}
    summary = {**s, **g4, **extra}
    if a.hud_jsonl:
        out["hud"] = score_hud(filter_window(read_hud_jsonl(a.hud_jsonl), window), items, refs, run_boxes, a.crop_top_frac, lead)
        summary["hud"] = {k: out["hud"][k] for k in ("n", "agree_rate", "g4_mean_px", "g4_p50_px", "g4_p90_px",
                                                      "time_offset_ms_p50", "time_offset_ms_p95", "nl_rate", "ja_p90_px", "ov_rate")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
