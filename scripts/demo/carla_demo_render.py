"""Offline render of a CARLA safe-gap capture + pipeline outputs into demo videos (no CARLA needed).

For each episode the script joins capture frames (JPEG + ground truth) with the
per-episode perception run (track / lane / corridor / range-risk jsonl), runs the
live ``GapEngine`` (hybrid lead selection), draws the live overlay and appends a
right-hand ground-truth panel.  Outputs per episode under ``--out/<episode>/``:
``demo.mp4``, three PNG stills and ``summary.json``; plus ``--out/index.md``.

  python scripts/demo/carla_demo_render.py --capture <capture_dir> --runs <runs_dir> \
      --all --out <out_dir> [--fusion-rows rows.jsonl]

Research prototype - not a safety system.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

NOTE = "Research prototype - not a safety system"
PANEL_W = 360
HEADER_H = 30
MIN_CONTENT_H = 300
DEFAULT_RULE = REPO_ROOT / "configs" / "risk" / "safe_gap_rule_v2.json"
KNOWN_STATES = ("SAFE", "TOO_CLOSE")


# --------------------------------------------------------------------------- io
def open_text(path: Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def iter_jsonl(path: Path):
    with open_text(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def find_stream(parallel_dir: Path, stem: str) -> Path | None:
    for suffix in (".jsonl", ".jsonl.gz"):
        p = Path(parallel_dir) / f"{stem}{suffix}"
        if p.is_file():
            return p
    return None


def _finite(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def load_capture(capture_dir: Path) -> dict[str, list[dict]]:
    """frames.jsonl -> {episode: rows sorted by frame_file}."""
    path = find_stream(capture_dir, "frames")
    if path is None:
        raise SystemExit(f"no frames.jsonl in {capture_dir}")
    eps: dict[str, list[dict]] = {}
    for row in iter_jsonl(path):
        ep = row.get("episode")
        if ep is None:
            continue
        eps.setdefault(str(ep), []).append(row)
    for rows in eps.values():
        rows.sort(key=lambda r: (str(r.get("frame_file", "")), str(r.get("frame_id", ""))))
    return eps


def load_fusion_rows(path: Path | None) -> tuple[dict, dict]:
    by_ep: dict[tuple[str, str], dict] = {}
    by_fid: dict[str, dict] = {}
    if path is None:
        return by_ep, by_fid
    for row in iter_jsonl(Path(path)):
        fid = row.get("frame_id")
        if fid is None:
            continue
        by_fid[str(fid)] = row
        if row.get("episode") is not None:
            by_ep[(str(row["episode"]), str(fid))] = row
    return by_ep, by_fid


def discover_runs(runs_dir: Path) -> dict[str, Path]:
    """Map capture episode name -> run parallel dir via source.sequence_id of track_frames rows."""
    found: dict[str, Path] = {}
    parents: set[Path] = set()
    for pat in ("track_frames.jsonl", "track_frames.jsonl.gz"):
        for p in Path(runs_dir).rglob(pat):
            parents.add(p.parent)
    for par in sorted(parents):
        tf = find_stream(par, "track_frames")
        if tf is None:
            continue
        seq = None
        for row in iter_jsonl(tf):
            seq = (row.get("source") or {}).get("sequence_id")
            if seq is None:
                fid = str(row.get("frame_id", ""))
                if "_" in fid:
                    seq = fid.rsplit("_", 1)[0]
            break
        if seq is not None:
            found.setdefault(str(seq), par)
    return found


class RunRows:
    """Per-frame rows of one pipeline run, keyed by frame_id string."""

    def __init__(self) -> None:
        self.track: dict[str, dict] = {}
        self.lane: dict[str, dict] = {}
        self.corridor: dict[str, dict] = {}
        self.risk: dict[str, list[dict]] = {}

    @classmethod
    def load(cls, parallel_dir: Path) -> "RunRows":
        rr = cls()
        streams = (("track_frames", rr.track), ("lane_frames", rr.lane), ("corridor_frames", rr.corridor))
        for stem, store in streams:
            p = find_stream(parallel_dir, stem)
            if p is None:
                continue
            for row in iter_jsonl(p):
                fid = row.get("frame_id")
                if fid is None:
                    continue
                if stem == "track_frames":  # drop heavy masks
                    keep = ("track_id", "label", "broad_class", "class", "bbox_xyxy_px")
                    row = {
                        "timestamp_ns": row.get("timestamp_ns"),
                        "detections": [{k: d.get(k) for k in keep} for d in (row.get("detections") or [])],
                    }
                store[str(fid)] = row
        p = find_stream(parallel_dir, "track_range_risk")
        if p is not None:
            for row in iter_jsonl(p):
                fid = row.get("frame_id")
                if fid is not None:
                    rr.risk.setdefault(str(fid), []).append(row)
        return rr

    def frame(self, fid: str):
        return (
            self.track.get(fid),
            self.lane.get(fid),
            self.corridor.get(fid),
            self.risk.get(fid, []),
        )


# ------------------------------------------------------------------ per frame
def build_frame_result(fid: str, t_fallback_ns: int, runs: RunRows | None):
    from adas_baselines.app.backends import FrameResult

    track, lane, corridor, risk = (None, None, None, []) if runs is None else runs.frame(fid)
    t_candidates = [r.get("timestamp_ns") for r in risk]
    t_candidates += [(track or {}).get("timestamp_ns"), (corridor or {}).get("timestamp_ns")]
    ts = [int(t) for t in t_candidates if t is not None]
    t_ns = max(ts) if ts else int(t_fallback_ns)
    return FrameResult(
        frame_id=0,
        t_ns=t_ns,
        track_rows=list((track or {}).get("detections") or []),
        lane_row=lane,
        corridor_row=corridor,
        risk_rows=list(risk),
    )


def speed_for(row: dict, fusion_row: dict | None, last_zoh: float | None):
    """Return (speed_mps, sigma, source, new_last_zoh)."""
    if fusion_row is not None:
        v = _finite(fusion_row.get("fused_speed_mps_L0"))
        if v is not None:
            return v, 0.0, "fused", last_zoh
    v = _finite(row.get("sim_gps_speed_mps_L0"))
    if v is not None:
        return v, None, "gps_zoh", v
    if last_zoh is not None:
        return last_zoh, None, "gps_zoh", last_zoh
    return None, None, "none", last_zoh


def gt_assess(row: dict, rule: dict) -> dict:
    from adas_baselines.risk.safe_gap import assess

    gap = _finite(row.get("gt_gap_m"))
    spd = _finite(row.get("gt_speed_mps"))
    adverse = bool(row.get("weather_adverse", False))
    out = assess(gap, 0.0, spd, 0.0, rule, adverse=adverse, k=0.0)
    return {
        "gt_gap_m": gap,
        "gt_speed_mps": spd,
        "gt_required_gap_m": out.get("required_gap_m"),
        "gt_state": out.get("state"),
        "adverse": adverse,
    }


# -------------------------------------------------------------------- drawing
def _put(img, text, org, scale=0.5, color=(235, 235, 235), thick=1):
    import cv2

    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _fmt(v, nd=1, unit=""):
    return "n/a" if v is None else f"{float(v):.{nd}f}{unit}"


def _state_color(state):
    return {"SAFE": (60, 200, 60), "TOO_CLOSE": (70, 70, 235)}.get(str(state), (170, 170, 170))


def compose(img_overlay, row: dict, gt: dict, gap: dict, agree: bool | None, err: float | None):
    """Header strip on top, GT panel on the right."""
    import cv2
    import numpy as np

    h, w = img_overlay.shape[:2]
    content_h = max(h, MIN_CONTENT_H)
    total_w = w + PANEL_W
    total_h = content_h + HEADER_H
    total_w += total_w % 2
    total_h += total_h % 2
    canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)
    canvas[HEADER_H:HEADER_H + h, 0:w] = img_overlay

    # header: episode + weather
    canvas[0:HEADER_H, :] = (45, 45, 45)
    adv = " (adverse)" if gt["adverse"] else ""
    t_txt = _fmt(_finite(row.get("t_s")), 1, "s")
    head = f"{row.get('episode', '?')} | {row.get('weather', '?')}{adv} | t={t_txt}"
    _put(canvas, head, (8, 21), 0.55, (255, 255, 255))

    # right-hand ground-truth panel
    x0 = w + 12
    y0 = HEADER_H
    canvas[y0:, w:] = (28, 28, 28)
    cv2.line(canvas, (w, y0), (w, total_h), (90, 90, 90), 1)
    y = y0 + 26
    _put(canvas, "GROUND TRUTH", (x0, y), 0.6, (80, 220, 220), 2)
    y += 26
    spd = gt["gt_speed_mps"]
    _put(canvas, "speed   " + _fmt(None if spd is None else spd * 3.6, 1, " km/h"), (x0, y))
    y += 22
    _put(canvas, "gap     " + _fmt(gt["gt_gap_m"], 2, " m"), (x0, y))
    y += 22
    rule_txt = "rule v2 x2" if gt["adverse"] else "rule v2"
    _put(canvas, "req gap " + _fmt(gt["gt_required_gap_m"], 1, " m") + f" ({rule_txt})", (x0, y))
    y += 22
    _put(canvas, f"state   {gt['gt_state']}", (x0, y), 0.55, _state_color(gt["gt_state"]), 2)
    y += 32
    _put(canvas, "PREDICTED", (x0, y), 0.6, (80, 220, 220), 2)
    y += 26
    _put(canvas, f"state   {gap.get('state')}", (x0, y), 0.55, _state_color(gap.get("state")), 2)
    y += 22
    _put(canvas, "range   " + _fmt(gap.get("range_m"), 2, " m"), (x0, y))
    y += 22
    _put(canvas, "speed   " + _fmt(gap.get("speed_kmh"), 1, " km/h") + f" [{gap.get('speed_source')}]", (x0, y))
    y += 30
    mx, my = x0 + 12, y - 6
    if agree is True:
        pts = np.array([[mx - 10, my], [mx - 3, my + 8], [mx + 12, my - 12]], np.int32)
        cv2.polylines(canvas, [pts], False, (60, 200, 60), 3, cv2.LINE_AA)
        label = "check: agree"
    elif agree is False:
        cv2.line(canvas, (mx - 10, my - 12), (mx + 10, my + 8), (60, 60, 230), 3, cv2.LINE_AA)
        cv2.line(canvas, (mx - 10, my + 8), (mx + 10, my - 12), (60, 60, 230), 3, cv2.LINE_AA)
        label = "cross: disagree"
    else:
        cv2.line(canvas, (mx - 10, my - 2), (mx + 10, my - 2), (150, 150, 150), 3, cv2.LINE_AA)
        label = "n/a (no prediction)"
    _put(canvas, label, (x0 + 34, y), 0.55)
    y += 26
    _put(canvas, "range err (pred-GT) " + _fmt(err, 2, " m"), (x0, y))

    _put(canvas, NOTE, (x0, total_h - 10), 0.45, (190, 190, 190))
    return canvas


def load_jpeg(path: Path):
    import cv2
    import numpy as np

    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def write_png(path: Path, img) -> None:
    import cv2

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"png encode failed: {path}")
    Path(path).write_bytes(buf.tobytes())


# ------------------------------------------------------------------- episode
def render_episode(
    episode: str,
    rows: list[dict],
    capture_dir: Path,
    runs: RunRows | None,
    run_dir: Path | None,
    fusion: tuple[dict, dict],
    rule: dict,
    rule_path: Path,
    out_dir: Path,
    range_offset_m: float,
    fps: float,
    max_frames: int | None = None,
    lead_mode: str = "hybrid_img",
) -> dict:
    import cv2
    from adas_baselines.app import overlay
    from adas_baselines.app.gap_engine import GapEngine

    out_dir.mkdir(parents=True, exist_ok=True)
    adverse = bool(rows[0].get("weather_adverse", False)) if rows else False
    engine = GapEngine(rule_path=rule_path, adverse=adverse, k=0.0, lead_mode=lead_mode)
    fus_ep, fus_fid = fusion

    writer = None
    wsize = None
    last_zoh = None
    n_frames = n_missing = 0
    n_pred = n_both_state = n_agree = 0
    rel_errs: list[float] = []
    first_tc = first_safe = None
    best_err = None  # (abs_err, canvas, frame_id)
    stills: dict[str, str | None] = {"first_too_close": None, "first_safe": None, "max_range_error": None}
    video_path = out_dir / "demo.mp4"
    try:
        for row in rows[: max_frames if max_frames else None]:
            fid = str(row.get("frame_id"))
            bgr = load_jpeg(capture_dir / str(row.get("frame_file", "")))
            if bgr is None:
                n_missing += 1
                continue
            t_s = _finite(row.get("t_s")) or 0.0
            fres = build_frame_result(fid, int(t_s * 1e9), runs)
            frow = fus_ep.get((episode, fid)) or fus_fid.get(fid)
            v, sig, src, last_zoh = speed_for(row, frow, last_zoh)
            gap = engine.step(
                n_frames, fres.t_ns, fres.risk_rows, fres.corridor_row, (v, sig, src),
                track_rows=fres.track_rows,
                lane_row=fres.lane_row,
                range_offset_m=range_offset_m,
            )
            gt = gt_assess(row, rule)
            gt_metrics = {"gt": {"gt_gap_m": gt["gt_gap_m"], "gt_speed_mps": gt["gt_speed_mps"]}}
            over = overlay.draw(bgr, fres, gap, gt_metrics)

            pred_state = gap.get("state")
            pred_range = gap.get("range_m")
            has_pred = pred_state in KNOWN_STATES
            agree = None
            if has_pred and gt["gt_state"] in KNOWN_STATES:
                agree = pred_state == gt["gt_state"]
            err = None
            if pred_range is not None and gt["gt_gap_m"] is not None:
                err = float(pred_range) - float(gt["gt_gap_m"])
            canvas = compose(over, row, gt, gap, agree, err)

            n_frames += 1
            n_pred += int(has_pred)
            if agree is not None:
                n_both_state += 1
                n_agree += int(agree)
            if err is not None and abs(gt["gt_gap_m"]) > 1e-6:
                rel_errs.append(abs(err) / abs(float(gt["gt_gap_m"])))
            if pred_state == "TOO_CLOSE" and first_tc is None:
                first_tc = (canvas, fid)
            if pred_state == "SAFE" and first_safe is None:
                first_safe = (canvas, fid)
            if err is not None and (best_err is None or abs(err) > best_err[0]):
                best_err = (abs(err), canvas, fid)

            if writer is None:
                wsize = (canvas.shape[1], canvas.shape[0])
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), wsize)
                if not writer.isOpened():
                    raise RuntimeError(f"cannot open VideoWriter for {video_path}")
            if (canvas.shape[1], canvas.shape[0]) != wsize:
                canvas = cv2.resize(canvas, wsize, interpolation=cv2.INTER_AREA)
            writer.write(canvas)
    finally:
        if writer is not None:
            writer.release()

    for key, item, name in (
        ("first_too_close", first_tc, "still_first_too_close.png"),
        ("first_safe", first_safe, "still_first_safe.png"),
    ):
        if item is not None:
            write_png(out_dir / name, item[0])
            stills[key] = item[1]
    if best_err is not None:
        write_png(out_dir / "still_max_range_error.png", best_err[1])
        stills["max_range_error"] = best_err[2]

    summary = {
        "note": NOTE,
        "episode": episode,
        "weather": rows[0].get("weather") if rows else None,
        "weather_adverse": adverse,
        "run_dir": None if run_dir is None else str(run_dir),
        "frames": n_frames,
        "frames_missing_jpeg": n_missing,
        "agreement_rate": (n_agree / n_both_state) if n_both_state else None,
        "agreement_n": n_both_state,
        "coverage": (n_pred / n_frames) if n_frames else None,
        "range_absrel_p50": statistics.median(rel_errs) if rel_errs else None,
        "range_absrel_n": len(rel_errs),
        "range_offset_m": range_offset_m,
        "rule": str(rule_path),
        "fps": fps,
        "video": "demo.mp4" if n_frames else None,
        "stills_frame_ids": stills,
    }
    text = json.dumps(summary, indent=1, ensure_ascii=False) + "\n"
    (out_dir / "summary.json").write_text(text, encoding="utf-8")
    return summary


def write_index(out: Path, summaries: list[dict]) -> None:
    def f(v, nd=3):
        return "n/a" if v is None else f"{v:.{nd}f}"

    lines = [
        "# CARLA demo render index",
        "",
        f"_{NOTE}_",
        "",
        "| episode | weather | frames | agreement_rate | coverage | range_absrel_p50 | video |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        link = f"[demo.mp4]({s['episode']}/demo.mp4)" if s.get("video") else "-"
        lines.append(
            f"| {s['episode']} | {s.get('weather')} | {s['frames']} | {f(s['agreement_rate'])} | "
            f"{f(s['coverage'])} | {f(s['range_absrel_p50'])} | {link} |"
        )
    (out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", type=Path, required=True,
                    help="capture dir (frames.jsonl + frames/<episode>/NNNNNN.jpg)")
    ap.add_argument("--runs", type=Path, required=True,
                    help="dir of per-episode pipeline runs (runtime/parallel/*.jsonl[.gz])")
    ap.add_argument("--fusion-rows", type=Path, default=None,
                    help="optional jsonl with episode, frame_id, fused_speed_mps_L0")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--episodes", default=None, help="comma-separated episode names")
    grp.add_argument("--all", action="store_true", help="render every episode in the capture")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rule", type=Path, default=DEFAULT_RULE)
    ap.add_argument("--range-offset-m", type=float, default=1.625)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-frames", type=int, default=None, help="optional per-episode frame cap (debug)")
    ap.add_argument("--lead-mode", choices=("hybrid", "hybrid_img"), default="hybrid_img")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from adas_baselines.risk.safe_gap import load_rule

    rule = load_rule(args.rule)
    capture = load_capture(args.capture)
    if args.all:
        episodes = sorted(capture)
    else:
        episodes = [e.strip() for e in args.episodes.split(",") if e.strip()]
        missing = [e for e in episodes if e not in capture]
        if missing:
            raise SystemExit(f"episodes not in capture: {missing}")
    run_map = discover_runs(args.runs)
    fusion = load_fusion_rows(args.fusion_rows)
    args.out.mkdir(parents=True, exist_ok=True)

    summaries = []
    for ep in episodes:
        run_dir = run_map.get(ep)
        runs = RunRows.load(run_dir) if run_dir is not None else None
        if runs is None:
            print(f"[warn] no pipeline run matched episode {ep}; rendering without perception", file=sys.stderr)
        s = render_episode(
            ep, capture[ep], args.capture, runs, run_dir, fusion, rule, args.rule,
            args.out / ep, args.range_offset_m, args.fps, args.max_frames,
            lead_mode=args.lead_mode,
        )
        summaries.append(s)
        print(f"{ep}: frames={s['frames']} agreement={s['agreement_rate']} coverage={s['coverage']}")
    write_index(args.out, summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
