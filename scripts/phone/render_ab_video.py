"""A/B demo video (amendment_5.gates.display): the same clip segments shown side by side, one panel per run / HUD log, for the user's review.

For every clip frame inside the --segments (seconds of the clip, [start, end) at the clip frame rate) each panel draws on that frame:
  - the lanes: the HUD lanes of that frame (panel key hud=<hud_lanes.jsonl>, lane_replay format, the HUD frame nearest in time) or
    the latest lanes.csv result of run=<dir> whose video_ms <= the frame time (not drawn when older than 2 s); ego pair (nearest
    lane left / right of the image centre at y_ref, as score_g3_frame) thick yellow, the other lanes thin grey;
  - the boxes of the tracks.csv frame nearest to the frame time (<= 1 s away): lead red, a track with a cut-in warning (events.csv
    kind "cutin", detail track=<id>;..., shown for 2 s from its frame) orange, the others green;
  - the lead range / TTC text (the is_lead row of that tracks.csv frame) and the warning level banner (its level: 0 SAFE, 1 WARNING,
    2 DANGER; plus a CUT-IN banner while a cut-in warning is active).
--ref-clrnet adds a panel with the CLRNet-R18 lanes computed on the PC for every frame (same app crop as score_g3_frame.py, on the clip
frame resized to the bitmap of the first run panel, else the clip size). Panels are scaled to 1920 // n_panels wide and put side by side
(1920 wide output, panel height = clip aspect, even); output 30 fps H.264 (cv2 avc1), mp4v fallback. Next to the output: README.md
(panels, runs, commit, segment times) and <out>.json (params, frames written).

Panel spec (--panel, 2-4 times): "label=<name>,run=<dir>" and / or "hud=<hud_lanes.jsonl>"; optional tracks=<tracks.csv> (default
<run>/tracks.csv), events=<events.csv> (default next to tracks.csv / in the run), size=<W>x<H> (bitmap size of the HUD lanes and boxes
when the panel has no lanes.csv, default the clip size). With run + hud the lanes are the HUD's and the run gives tracks / events.

  PYTHONPATH=<main repo>/src D:/FA26AI71_lane_phone/venv/Scripts/python.exe scripts/phone/render_ab_video.py \
      --clip D:/FA26AI71_d4/phone_e5/clips/a73_130656_20min.mp4 --segments "330-390,440-500,560-620" \
      --panel "label=F17,run=E:/adastest_data/runs/P/F17_r1" \
      --panel "label=F18 HUD,hud=D:/FA26AI71_d4/out/lane_a4/sim_v2/hud_lanes.jsonl,tracks=E:/adastest_data/runs/P/F18_r1/tracks.csv" \
      --ref-clrnet E:/week_runs/models/clrnet-r18.onnx --out D:/FA26AI71_d4/out/lane_a4/ab_demo/ab_vn.mp4

PYTHONPATH must contain <repo>/src only for --ref-clrnet (needs cv2 + onnxruntime, no torch). Outputs go under D:/FA26AI71_d4/out/lane_a4/
(never inside the repo). stdout gets one JSON summary line.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_g3_frame as g3  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_W = 1920
FPS_OUT = 30
DEFAULT_CROP_TOP = 0.17
TRACK_MAX_GAP_MS = 1000       # a tracks.csv frame farther than this from the clip frame is not drawn
HUD_MAX_GAP_MS = 1000
LANE_MAX_AGE_MS = 2000        # a lanes.csv result older than this is not drawn
CUTIN_HOLD_MS = 2000          # a cut-in event colours its track orange for this long
LOAD_MARGIN_MS = 5000
LEVEL_NAMES = {0: "SAFE", 1: "WARNING", 2: "DANGER"}
# BGR
RED, GREEN, ORANGE, YELLOW, GREY = (0, 0, 255), (0, 200, 0), (0, 140, 255), (0, 255, 255), (190, 190, 190)
LEVEL_COLORS = {0: (0, 150, 0), 1: (0, 170, 255), 2: (0, 0, 220)}


# ---------------------------------------------------------------- argument parsing (pure)


def parse_segments(s: str) -> list[tuple[float, float]]:
    """'330-390,440-500' -> [(330.0, 390.0), (440.0, 500.0)] (clip seconds, end > start >= 0)."""
    out = []
    for part in (s or "").split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", part)
        if not m:
            raise ValueError(f"bad segment {part!r} (expected START-END in seconds)")
        a, b = float(m.group(1)), float(m.group(2))
        if b <= a:
            raise ValueError(f"segment {part!r}: end must be greater than start")
        out.append((a, b))
    if not out:
        raise ValueError("no segments")
    return out


PANEL_KEYS = ("label", "run", "hud", "tracks", "events", "size")


def parse_panel(s: str) -> dict:
    """'label=F17,run=DIR,tracks=CSV' -> {"label", "run", "hud", "tracks", "events", "size"} (missing keys None). Needs a label and a run or hud."""
    d: dict = {k: None for k in PANEL_KEYS}
    for part in (s or "").split(","):
        if not part.strip():
            continue
        if "=" not in part:
            raise ValueError(f"bad panel part {part!r} (expected key=value)")
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        if k not in PANEL_KEYS:
            raise ValueError(f"unknown panel key {k!r} (allowed: {', '.join(PANEL_KEYS)})")
        d[k] = v
    if not d["label"]:
        raise ValueError(f"panel {s!r} has no label=")
    if not d["run"] and not d["hud"]:
        raise ValueError(f"panel {s!r} needs run=<dir> or hud=<hud_lanes.jsonl>")
    if d["size"] is not None:
        m = re.fullmatch(r"(\d+)x(\d+)", d["size"])
        if not m:
            raise ValueError(f"panel size {d['size']!r} is not WxH")
        d["size"] = (int(m.group(1)), int(m.group(2)))
    return d


def segment_frames(segments, fps: float) -> list[tuple[int, float]]:
    """[(clip frame index, time ms)] of every frame of the segments: indices round(start * fps) .. round(end * fps) - 1."""
    out = []
    for a, b in segments:
        for i in range(int(round(a * fps)), int(round(b * fps))):
            out.append((i, i * 1000.0 / fps))
    return out


def panel_geometry(n_panels: int, clip_w: int, clip_h: int) -> tuple[int, int, int]:
    """(panel width, panel height, output width): width = 1920 // n, height = clip aspect rounded up to an even number."""
    pw = OUT_W // n_panels
    ph = int(round(clip_h * pw / float(clip_w)))
    ph += ph % 2
    return pw, ph, pw * n_panels


# ---------------------------------------------------------------- run files


def _f(v):
    return None if v is None or v == "" else float(v)


def read_track_frames(path) -> dict[int, list[dict]]:
    """tracks.csv -> {video_ms: [row, ...]} with every row (real and predicted): {"track_id", "cls", "conf", "box", "range_m", "ttc_s",
    "level", "is_lead", "predicted"}; rows without a video_ms are skipped."""
    out: dict[int, list[dict]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        need = ("video_ms", "track_id", "cls", "x1", "y1", "x2", "y2")
        missing = [c for c in need if c not in (rd.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path} lacks columns {missing}: {rd.fieldnames}")
        for r in rd:
            if r["video_ms"] == "":
                continue
            out.setdefault(int(float(r["video_ms"])), []).append({
                "track_id": int(float(r["track_id"])) if r["track_id"] != "" else None,
                "cls": r["cls"], "conf": _f(r.get("conf")),
                "box": (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])),
                "range_m": _f(r.get("range_m")), "ttc_s": _f(r.get("ttc_s")),
                "level": int(float(r["level"])) if r.get("level") not in (None, "") else 0,
                "is_lead": int(float(r["is_lead"])) == 1 if r.get("is_lead") not in (None, "") else False,
                "predicted": int(float(r["predicted"])) if r.get("predicted") not in (None, "") else 0})
    return out


def read_ns_map(paths) -> list[tuple[int, int]]:
    """[(t_ns, video_ms)] ascending by t_ns from the first existing csv of `paths` that has both columns (metrics.csv, tracks.csv)."""
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        rows = []
        with open(p, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            if "t_ns" not in (rd.fieldnames or []) or "video_ms" not in (rd.fieldnames or []):
                continue
            for r in rd:
                if r["t_ns"] != "" and r["video_ms"] != "":
                    rows.append((int(float(r["t_ns"])), int(float(r["video_ms"]))))
        if rows:
            rows.sort()
            return rows
    return []


def read_cutin_events(events_csv, ns_map) -> list[tuple[int, int | None]]:
    """[(video_ms, track_id | None)] of the kind == "cutin" rows of events.csv (detail "track=<id>;tlc=<s>;range=<m>"); the video time of a
    row is the video_ms of the ns_map entry nearest to its t_ns. Without an ns_map the rows cannot be placed in the video: []."""
    p = Path(events_csv)
    if not p.exists() or not ns_map:
        return []
    ts = [t for t, _ in ns_map]
    out = []
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("kind") != "cutin" or r.get("t_ns", "") == "":
                continue
            t = int(float(r["t_ns"]))
            k = bisect.bisect_left(ts, t)
            j = min(range(max(k - 1, 0), min(k + 1, len(ts))), key=lambda c: (abs(ts[c] - t), ts[c]))
            m = re.search(r"track=(-?\d+)", r.get("detail", "") or "")
            out.append((ns_map[j][1], int(m.group(1)) if m else None))
    out.sort(key=lambda e: (e[0], -1 if e[1] is None else e[1]))
    return out


def nearest_time(times: list, t: float, max_gap: float | None = None):
    """The element of the ascending list `times` nearest to t (a tie goes to the earlier one); None when empty or farther than max_gap."""
    if not times:
        return None
    k = bisect.bisect_left(times, t)
    best = min(times[max(k - 1, 0):k + 1], key=lambda c: (abs(c - t), c))
    return None if max_gap is not None and abs(best - t) > max_gap else best


def active_cutins(events: list[tuple[int, int | None]], t_ms: float) -> tuple[bool, set]:
    """(a cut-in warning is active, its track ids) at t_ms: events with ms <= t < ms + CUTIN_HOLD_MS."""
    ids, active = set(), False
    for ms, tid in events:
        if ms <= t_ms < ms + CUTIN_HOLD_MS:
            active = True
            if tid is not None:
                ids.add(tid)
    return active, ids


def normalize_lanes(lanes, w: float, h: float, crop_top_frac: float) -> list[tuple[np.ndarray, str]]:
    """[(lane / [w, h], role)] with role "left" / "right" for the ego pair (score_g3_frame at y_ref of the app crop) else "other"."""
    top, ch = g3.app_crop(int(w), int(h), crop_top_frac)
    left, right = g3.ego_pair(lanes, float(w), top + g3.Y_REF_FRAC * ch)
    out = []
    for ln in lanes:
        a = np.asarray(ln, dtype=float).reshape(-1, 2)
        role = "left" if ln is left else "right" if ln is right else "other"
        out.append((a / np.array([float(w), float(h)]), role))
    return out


def empty_state() -> dict:
    return {"lanes": [], "lane_age_ms": None, "boxes": [], "lead_range_m": None, "lead_ttc_s": None, "level": 0, "cutin": False,
            "has_tracks": False, "track_ms": None}


# ---------------------------------------------------------------- panels (state of a panel at a clip time)


class FilePanel:
    """A run dir (lanes.csv) and / or a HUD log (hud_lanes.jsonl) plus the tracks.csv / events.csv of the run. Everything is loaded once,
    restricted to the time window of the segments (+ 5 s)."""

    def __init__(self, label, lane_times, lane_entries, lane_mode, tracks, cutins, box_size, info):
        self.label = label
        self.lane_times = lane_times            # ascending video_ms
        self.lane_entries = lane_entries        # per time: [(normalized lane, role)]
        self.lane_mode = lane_mode              # "hud" (nearest frame) or "lanes" (latest result <= t)
        self.tracks = tracks                    # {video_ms: [row]} or None
        self.track_times = sorted(tracks) if tracks else []
        self.cutins = cutins
        self.box_size = box_size
        self.info = info

    def state(self, t_ms: float, frame=None) -> dict:
        st = empty_state()
        if self.lane_times:
            k = None
            if self.lane_mode == "hud":
                tm = nearest_time(self.lane_times, t_ms, HUD_MAX_GAP_MS)
                k = None if tm is None else bisect.bisect_left(self.lane_times, tm)
            else:
                j = bisect.bisect_right(self.lane_times, t_ms) - 1       # latest result with video_ms <= t
                k = j if j >= 0 and t_ms - self.lane_times[j] <= LANE_MAX_AGE_MS else None
            if k is not None:
                st["lanes"] = self.lane_entries[k]
                st["lane_age_ms"] = t_ms - self.lane_times[k]
        st["has_tracks"] = self.tracks is not None
        tm = nearest_time(self.track_times, t_ms, TRACK_MAX_GAP_MS)
        st["cutin"], ids = active_cutins(self.cutins, t_ms)
        if tm is not None:
            st["track_ms"] = tm
            bw, bh = float(self.box_size[0]), float(self.box_size[1])
            lead_done = False
            for r in self.tracks[tm]:
                x1, y1, x2, y2 = r["box"]
                role = "lead" if r["is_lead"] else "cutin" if r["track_id"] in ids else "other"
                st["boxes"].append({"box": (x1 / bw, y1 / bh, x2 / bw, y2 / bh), "role": role, "track_id": r["track_id"],
                                    "cls": r["cls"]})
                if r["is_lead"] and not lead_done:
                    lead_done = True
                    st["lead_range_m"], st["lead_ttc_s"], st["level"] = r["range_m"], r["ttc_s"], r["level"]
        return st


class ClrnetPanel:
    """CLRNet-R18 lanes computed on the PC for the clip frame (the app crop of score_g3_frame on the frame resized to `size`)."""

    def __init__(self, sess, size, crop_top_frac, label="CLRNet-R18 (PC reference)"):
        self.label, self.sess, self.size, self.crop_top_frac = label, sess, size, crop_top_frac
        self.info = {"label": label, "kind": "clrnet", "size": list(size), "crop_top_frac": crop_top_frac}

    def state(self, t_ms: float, frame=None) -> dict:
        import cv2
        w, h = self.size
        top, ch = g3.app_crop(w, h, self.crop_top_frac)
        img = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
        st = empty_state()
        st["lanes"] = normalize_lanes(g3.clrnet_lanes(self.sess, img, top, ch), w, h, self.crop_top_frac)
        st["lane_age_ms"] = 0.0
        return st


def load_file_panel(spec: dict, clip_wh, crop_top_frac: float, t_lo_ms: float, t_hi_ms: float) -> FilePanel:
    """Build a FilePanel from a parse_panel dict, reading only what falls inside [t_lo_ms, t_hi_ms] (+ 5 s)."""
    lo, hi = t_lo_ms - LOAD_MARGIN_MS, t_hi_ms + LOAD_MARGIN_MS
    run = Path(spec["run"]) if spec["run"] else None
    items = []
    if run is not None and (run / "lanes.csv").exists():
        items = g3.read_run_items(run)
        items.sort(key=lambda r: (r["video_ms"], r["seq"]))
    elif run is not None and not spec["hud"]:
        raise SystemExit(f"panel {spec['label']!r}: {run}/lanes.csv does not exist")
    # bitmap size of the lanes / boxes: size=, else the first lanes.csv row of the run, else the clip
    size = spec["size"] or ((items[0]["img_w"], items[0]["img_h"]) if items else tuple(clip_wh))
    lane_times: list[int] = []
    entries: list = []
    mode = "hud" if spec["hud"] else "lanes"
    n_lane_src = 0
    if spec["hud"]:
        for hf in g3.read_hud_jsonl(spec["hud"]):
            n_lane_src += 1
            if lo <= hf["video_ms"] <= hi:
                lane_times.append(hf["video_ms"])
                entries.append(normalize_lanes(g3.parse_lanes(hf["lanes"]), size[0], size[1], crop_top_frac))
    else:
        for it in items:
            n_lane_src += 1
            if lo - LANE_MAX_AGE_MS <= it["video_ms"] <= hi:
                lane_times.append(it["video_ms"])
                entries.append(normalize_lanes(g3.parse_lanes(it["lanes"]), it["img_w"], it["img_h"], crop_top_frac))
    tracks_path = Path(spec["tracks"]) if spec["tracks"] else (run / "tracks.csv" if run else None)
    tracks = None
    if tracks_path is not None and tracks_path.exists():
        tracks = {k: v for k, v in read_track_frames(tracks_path).items() if lo <= k <= hi}
    elif spec["tracks"]:
        raise SystemExit(f"panel {spec['label']!r}: tracks {spec['tracks']} does not exist")
    events_path = Path(spec["events"]) if spec["events"] else (run / "events.csv" if run else (tracks_path.parent / "events.csv" if tracks_path else None))
    cutins: list = []
    if events_path is not None and events_path.exists():
        ns_map = read_ns_map([events_path.parent / "metrics.csv"] + ([tracks_path] if tracks_path is not None else []))
        cutins = [e for e in read_cutin_events(events_path, ns_map) if lo - CUTIN_HOLD_MS <= e[0] <= hi]
    info = {"label": spec["label"], "kind": "hud" if spec["hud"] else "run", "run": spec["run"], "hud": spec["hud"],
            "tracks": str(tracks_path) if tracks is not None else None,
            "events": str(events_path) if events_path is not None and events_path.exists() else None,
            "bitmap_size": list(size), "lane_results_in_window": len(lane_times), "lane_source_total": n_lane_src,
            "cutin_events_in_window": len(cutins)}
    return FilePanel(spec["label"], lane_times, entries, mode, tracks, cutins, size, info)


# ---------------------------------------------------------------- drawing (cv2)


def _text(cv2, img, text, org, scale, color, bg=(0, 0, 0)):
    th = max(1, int(round(scale * 2)))
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = org
    cv2.rectangle(img, (x - 2, y - tht - 3), (x + tw + 2, y + base), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)
    return tht + base + 6


def draw_panel(frame: np.ndarray, state: dict, label: str, t_ms: float, pw: int, ph: int) -> np.ndarray:
    """One pw x ph panel: the clip frame resized, lanes, boxes, lead text, level banner (everything of `state`, normalized coordinates)."""
    import cv2
    img = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
    k = pw / 960.0
    scale = max(0.45, 0.7 * k)
    wh = np.array([pw, ph], dtype=float)
    for ln, role in sorted(state["lanes"], key=lambda e: e[1] != "other"):      # the ego pair is drawn last (on top)
        if len(ln) < 2:
            continue
        pts = np.round(ln * wh).astype(np.int32).reshape(-1, 1, 2)
        ego = role != "other"
        cv2.polylines(img, [pts], False, YELLOW if ego else GREY, max(2, int(round(4 * k))) if ego else max(1, int(round(2 * k))), cv2.LINE_AA)
    colors = {"lead": RED, "cutin": ORANGE, "other": GREEN}
    for role in ("other", "cutin", "lead"):
        for b in state["boxes"]:
            if b["role"] != role:
                continue
            x1, y1, x2, y2 = (np.array(b["box"]) * np.array([pw, ph, pw, ph])).round().astype(int)
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), colors[role], max(2, int(round(3 * k))))
    y = int(18 * max(k, 0.7)) + 4
    y += _text(cv2, img, f"{label}   t={t_ms / 1000.0:.2f}s", (6, y), scale, (255, 255, 255))
    if state["has_tracks"]:
        rng = state["lead_range_m"]
        ttc = state["lead_ttc_s"]
        _text(cv2, img, "lead " + (f"{rng:.1f} m" if rng is not None else "--") + "   TTC " + (f"{ttc:.1f} s" if ttc is not None else "--"),
              (6, y), scale, (255, 255, 255))
    bh = int(round(30 * max(k, 0.6)))
    level = int(state["level"])
    if state["has_tracks"]:
        cv2.rectangle(img, (0, ph - bh), (pw, ph), LEVEL_COLORS.get(level, LEVEL_COLORS[2]), -1)
        cv2.putText(img, LEVEL_NAMES.get(level, f"LEVEL {level}"), (8, ph - int(bh * 0.28)), cv2.FONT_HERSHEY_SIMPLEX, scale * 1.1,
                    (255, 255, 255), max(1, int(round(scale * 2))), cv2.LINE_AA)
    if state["cutin"]:
        cv2.rectangle(img, (0, ph - 2 * bh), (pw, ph - bh), ORANGE, -1)
        cv2.putText(img, "CUT-IN", (8, ph - bh - int(bh * 0.28)), cv2.FONT_HERSHEY_SIMPLEX, scale * 1.1, (0, 0, 0),
                    max(1, int(round(scale * 2))), cv2.LINE_AA)
    return img


def render_frame(frame: np.ndarray, panels, t_ms: float, pw: int, ph: int) -> np.ndarray:
    """Side-by-side composite (ph x pw * n x 3) of every panel's drawing of the same clip frame; a 2 px dark line separates the panels."""
    imgs = [draw_panel(frame, p.state(t_ms, frame), p.label, t_ms, pw, ph) for p in panels]
    out = np.hstack(imgs)
    for i in range(1, len(imgs)):
        out[:, i * pw - 1:i * pw + 1] = 20
    return out


# ---------------------------------------------------------------- video


def open_writer(path, size, fps: int, codecs):
    """cv2.VideoWriter with the first codec of `codecs` that opens -> (writer, codec)."""
    import cv2
    for c in codecs:
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*c), float(fps), tuple(size))
        if w.isOpened():
            return w, c
        w.release()
    raise SystemExit(f"cannot open a video writer for {path} with codecs {list(codecs)}")


def render_video(clip, segments, panels, out_path, codecs=("avc1", "mp4v"), progress=None) -> dict:
    """Render the segments of `clip` with `panels` (objects with .label and .state(t_ms, frame)) into out_path; returns the run info."""
    import cv2
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise SystemExit(f"cannot open clip {clip}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cw, chh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    pw, ph, ow = panel_geometry(len(panels), cw, chh)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    writer, codec = open_writer(out_path, (ow, ph), FPS_OUT, codecs)
    written, short = 0, []
    for a, b in segments:
        frames = segment_frames([(a, b)], fps)
        if not frames:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(frames[0][0]))
        n = 0
        for _, t_ms in frames:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(render_frame(frame, panels, t_ms, pw, ph))
            n += 1
            written += 1
            if progress and written % 100 == 0:
                progress(written)
        if n != len(frames):
            short.append({"segment": [a, b], "frames_written": n, "frames_expected": len(frames)})
    writer.release()
    cap.release()
    return {"codec": codec, "clip_fps": fps, "clip_size": [cw, chh], "panel_size": [pw, ph], "output_size": [ow, ph], "frames": written,
            "short_segments": short}


def git_commit(repo: Path = ROOT) -> str:
    try:
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "unknown"
    except Exception:
        return "unknown"


def readme_text(clip, segments, fps: float, panels_info, commit: str, info: dict, out_name: str, command: str) -> str:
    lines = [f"# A/B demo video: {out_name}", "",
             f"- clip: `{clip}` ({info['clip_size'][0]}x{info['clip_size'][1]}, {fps:.3f} fps)",
             f"- output: `{out_name}`, {info['output_size'][0]}x{info['output_size'][1]}, {FPS_OUT} fps, codec {info['codec']}, {info['frames']} frames",
             f"- commit: `{commit}`", "", "## Panels (left to right)", ""]
    for i, p in enumerate(panels_info, 1):
        src = p.get("kind")
        what = (f"run `{p['run']}`" if src == "run" else f"HUD log `{p['hud']}`" if src == "hud" else "CLRNet-R18 computed on the PC")
        extra = f", tracks `{p['tracks']}`" if p.get("tracks") else ""
        extra += f", events `{p['events']}`" if p.get("events") else ""
        lines.append(f"{i}. **{p['label']}**: {what}{extra}")
    lines += ["", "## Segments (clip time)", ""]
    for a, b in segments:
        lines.append(f"- {a:g}-{b:g} s (frames {int(round(a * fps))}-{int(round(b * fps)) - 1}, {b - a:g} s)")
    lines += ["", "## Legend", "", "- lanes: ego pair thick yellow, other lanes grey",
              "- boxes: lead red, cut-in track orange, others green; text = lead range / TTC; banner = warning level (SAFE / WARNING / DANGER)",
              "", "## Command", "", "```", command, "```", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--segments", required=True, help='clip seconds, "330-390,440-500,560-620"')
    ap.add_argument("--panel", action="append", required=True, help='"label=<name>,run=<dir>|hud=<hud_lanes.jsonl>,tracks=<csv>" (2-4 times)')
    ap.add_argument("--ref-clrnet", help="CLRNet-R18 onnx: adds a panel with the PC reference lanes")
    ap.add_argument("--crop-top-frac", type=float, default=DEFAULT_CROP_TOP)
    ap.add_argument("--codec", default="avc1,mp4v", help="comma list of fourcc codes tried in order")
    ap.add_argument("--commit", help="commit id for the README (default git rev-parse HEAD of the repo)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        segments = parse_segments(a.segments)
        specs = [parse_panel(p) for p in a.panel]
    except ValueError as e:
        ap.error(str(e))
    if not 2 <= len(specs) <= 4:
        ap.error(f"--panel must be given 2 to 4 times (got {len(specs)})")

    import cv2
    cap = cv2.VideoCapture(a.clip)
    if not cap.isOpened():
        raise SystemExit(f"cannot open clip {a.clip}")
    clip_wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    t_lo, t_hi = min(s[0] for s in segments) * 1000.0, max(s[1] for s in segments) * 1000.0
    panels = [load_file_panel(s, clip_wh, a.crop_top_frac, t_lo, t_hi) for s in specs]
    if a.ref_clrnet:
        import onnxruntime as ort
        sess = ort.InferenceSession(a.ref_clrnet, providers=["CPUExecutionProvider"])
        first_run = next((p for p in panels if p.info["kind"] == "run"), None)
        size = tuple(first_run.info["bitmap_size"]) if first_run else clip_wh
        panels.append(ClrnetPanel(sess, size, a.crop_top_frac))
    out_path = Path(a.out)
    info = render_video(a.clip, segments, panels, out_path, tuple(c.strip() for c in a.codec.split(",") if c.strip()),
                        progress=lambda n: print(f"frames {n}", file=sys.stderr))
    commit = a.commit or git_commit()
    command = "python scripts/phone/render_ab_video.py " + " ".join(sys.argv[1:] if argv is None else argv)
    infos = [p.info for p in panels]
    (out_path.parent / "README.md").write_text(readme_text(a.clip, segments, fps, infos, commit, info, out_path.name, command), encoding="utf-8")
    result = {"clip": a.clip, "out": str(out_path), "commit": commit, **info, "panels": infos,
              "segments": [{"start_s": s, "end_s": e, "frame_first": int(round(s * fps)), "frame_last": int(round(e * fps)) - 1} for s, e in segments],
              "params": {"out_width": OUT_W, "fps_out": FPS_OUT, "crop_top_frac": a.crop_top_frac, "track_max_gap_ms": TRACK_MAX_GAP_MS,
                         "hud_max_gap_ms": HUD_MAX_GAP_MS, "lane_max_age_ms": LANE_MAX_AGE_MS, "cutin_hold_ms": CUTIN_HOLD_MS,
                         "codecs": a.codec, "ref_clrnet": a.ref_clrnet}}
    out_path.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out_path), "frames": info["frames"], "output_size": info["output_size"], "codec": info["codec"],
                      "panels": [p.label for p in panels]}))


if __name__ == "__main__":
    main()
