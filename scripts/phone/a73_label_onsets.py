"""amendment 43 / tier 2: onset clips + label sheet for hand labelling (IVBSS definition).

  python scripts/phone/a73_label_onsets.py --variant base=RUNS1 --variant rule=RUNS2 --out OUT [--segments id1,id2] [--pre 5 --post 5]

Onset = lead level 0 -> >= 1 between consecutive video_ms of a run (max level over lead rows per video_ms). Onsets of different
variants within 1.0 s in the same segment are one onset. Writes OUT/clips/<onset_id>.mp4, labels.csv, README.md, sample20.csv.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SEG_RE = re.compile(r"\d{8}_\d{6}")
MERGE_S = 1.0
OUT_W = 960
SAMPLE_FRAC = 0.2
SAMPLE_SEED = 17
BRAKE_MS2 = -2.0
PROTOCOL = Path(__file__).resolve().parents[2] / "docs/reports/app/app_fps_protocol_v1.json"
DEFAULT_VIDEO_ROOT = "E:/A73_raw/drive_20261004/raw/Movies/LaneTeach"
DEFAULT_EGO_DIR = "E:/week_runs/ego"


def segment_id(name: str) -> str | None:
    m = SEG_RE.search(name)
    return m.group(0) if m else None


def lead_levels(tr: pd.DataFrame) -> pd.DataFrame:
    """One row per video_ms of the lead rows: max level, plus the row with that level (first on ties)."""
    lead = tr[pd.to_numeric(tr["is_lead"], errors="coerce").fillna(0) == 1].copy()
    lead["video_ms"] = pd.to_numeric(lead["video_ms"], errors="coerce")
    lead["level"] = pd.to_numeric(lead["level"], errors="coerce").fillna(0).astype(int)
    lead = lead.dropna(subset=["video_ms"]).sort_values(["video_ms", "level"], ascending=[True, False], kind="stable")
    return lead.drop_duplicates("video_ms").reset_index(drop=True)


def onsets_of(tr: pd.DataFrame) -> list[float]:
    """Onset times in seconds (video_ms of the row where the level goes 0 -> >= 1)."""
    lv = lead_levels(tr)
    out = []
    prev = None
    for ms, lvl in zip(lv["video_ms"], lv["level"]):
        if prev is not None and prev == 0 and lvl >= 1:
            out.append(float(ms) / 1000.0)
        prev = lvl
    return out


def merge_onsets(items: list[tuple[str, float]], variants: list[str]) -> list[dict]:
    """items: (variant, t_s) of one segment. Cluster sorted times; a cluster spans <= MERGE_S from its first onset."""
    items = sorted(items, key=lambda x: x[1])
    clusters: list[dict] = []
    for var, t in items:
        if clusters and t - clusters[-1]["t_s"] <= MERGE_S:
            clusters[-1]["variants"].add(var)
        else:
            clusters.append({"t_s": t, "variants": {var}})
    for c in clusters:
        c["in"] = {v: int(v in c["variants"]) for v in variants}
    return clusters


def ego_stats(ego: pd.DataFrame | None, t: float) -> tuple[float, float, int | str]:
    """speed km/h at t, min along over [t, t+3] s, brake flag."""
    if ego is None or ego.empty:
        return np.nan, np.nan, ""
    ms = ego["video_ms"].to_numpy(float)
    spd = float(np.interp(t * 1000.0, ms, ego["speed_mps"].to_numpy(float))) * 3.6
    w = ego[(ms >= t * 1000.0) & (ms <= (t + 3.0) * 1000.0)]["along_mps2"].dropna()
    if w.empty:
        return spd, np.nan, ""
    mn = float(w.min())
    return spd, mn, int(mn <= BRAKE_MS2)


def _box_px(row, w: int, h: int, scale: float = 1.0):
    """tracks.csv boxes are in source-video pixels (or fractions if all <= 1.5); `scale` maps source px -> frame px."""
    try:
        x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return None
    if not np.all(np.isfinite([x1, y1, x2, y2])):
        return None
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
        x1, x2, y1, y2 = x1 * w, x2 * w, y1 * h, y2 * h
    else:
        x1, y1, x2, y2 = x1 * scale, y1 * scale, x2 * scale, y2 * scale
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


def draw_overlay(frame: np.ndarray, row, t_s: float, speed_kmh: float, scale: float = 1.0) -> np.ndarray:
    """Lead box (row may be None), text line and red border when level >= 1. Returns the frame (in place).
    scale = frame width / source video width (boxes are logged in source pixels)."""
    h, w = frame.shape[:2]
    lvl = 0
    ttc_txt = "-"
    if row is not None:
        lvl = int(row["level"])
        ttc = pd.to_numeric(row.get("ttc_s"), errors="coerce")
        ttc_txt = f"{float(ttc):.1f}" if np.isfinite(ttc) else "-"
        box = _box_px(row, w, h, scale)
        if box is not None:
            col = (0, 0, 255) if lvl >= 1 else (0, 255, 0)
            cv2.rectangle(frame, box[:2], box[2:], col, 3)
            rng = pd.to_numeric(row.get("range_m"), errors="coerce")
            tag = f"LEAD {row.get('cls', '')} {float(rng):.0f}m" if np.isfinite(rng) else f"LEAD {row.get('cls', '')}"
            cv2.putText(frame, tag, (box[0], max(16, box[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, tag, (box[0], max(16, box[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    v_txt = f"{speed_kmh:.0f}" if np.isfinite(speed_kmh) else "-"
    cv2.putText(frame, f"t={t_s:.1f} v={v_txt} TTC={ttc_txt} lvl={lvl}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, f"t={t_s:.1f} v={v_txt} TTC={ttc_txt} lvl={lvl}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    if lvl >= 1:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
    return frame


def _open_writer(path: Path, fps: float, size: tuple[int, int]):
    for code in ("avc1", "mp4v"):
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), fps, size)
        if wr.isOpened():
            return wr
    raise RuntimeError(f"cannot open VideoWriter for {path}")


def _to_h264(path: Path) -> None:
    """Re-encode to H.264 with ffmpeg when available (OpenCV builds often lack an avc1 encoder)."""
    ff = shutil.which("ffmpeg")
    if not ff:
        return
    tmp = path.with_suffix(".h264.mp4")
    r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-an", str(tmp)], capture_output=True)
    if r.returncode == 0 and tmp.is_file():
        tmp.replace(path)
    elif tmp.exists():
        tmp.unlink()


def make_clip(video: Path, out: Path, t: float, pre: float, post: float, lead: pd.DataFrame | None,
              ego: pd.DataFrame | None) -> int:
    """Write the clip [t - pre, t + post] clamped to the video; returns the number of frames written."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        f0 = max(0, int(round((t - pre) * fps)))
        f1 = int(round((t + post) * fps))
        if n > 0:
            f1 = min(f1, n - 1)
        ow = OUT_W
        oh = int(round(H * ow / W / 2)) * 2
        ow -= ow % 2
        out.parent.mkdir(parents=True, exist_ok=True)
        wr = _open_writer(out, fps, (ow, oh))
        lms = lead["video_ms"].to_numpy(float) if lead is not None and len(lead) else np.empty(0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        written = 0
        for f in range(f0, f1 + 1):
            ok, fr = cap.read()
            if not ok:
                break
            fr = cv2.resize(fr, (ow, oh), interpolation=cv2.INTER_AREA)
            ts = f / fps
            row = None
            if len(lms):
                i = int(np.argmin(np.abs(lms - ts * 1000.0)))
                if abs(lms[i] - ts * 1000.0) <= 500.0:
                    row = lead.iloc[i]
            spd, _, _ = ego_stats(ego, ts)
            wr.write(draw_overlay(fr, row, ts, spd, ow / W))
            written += 1
        wr.release()
    finally:
        cap.release()
    _to_h264(out)
    return written


def read_readme_definition() -> str:
    d = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    return d["amendment_37"]["tier2_protocol"]["label"]


def write_readme(out: Path, variants: list[str], pre: float, post: float) -> None:
    txt = f"""# Onset labelling

One row per warning onset in `labels.csv`; the clip `clips/<onset_id>.mp4` shows [t - {pre:g} s, t + {post:g} s] of the forward video.
The red border marks frames with level >= 1; the green box is the lead track. Onset variants: {", ".join(variants)}.

## Definition (docs/reports/app/app_fps_protocol_v1.json, amendment_37 tier2_protocol.label)

{read_readme_definition()}

## Fill in (columns `label`, `threat_developed`, `note` of labels.csv)

- `label` in {{valid, invalid, unsure}}
- `threat_developed` in {{y, n}}
- `note`: free text

`imu_min_along_3s` and `imu_brake_2ms2` (1 if min along <= -2.0 m/s^2 within 3 s after onset) are automatic, do not edit.
`sample20.csv` lists a deterministic 20 % sample of onset_ids (seed {SAMPLE_SEED}) for the re-label pass (Cohen kappa).
"""
    (out / "README.md").write_text(txt, encoding="utf-8")


def sample_ids(ids: list[str]) -> list[str]:
    ids = sorted(ids)
    if not ids:
        return []
    k = min(len(ids), max(1, int(round(SAMPLE_FRAC * len(ids)))))
    return sorted(random.Random(SAMPLE_SEED).sample(ids, k))


def collect(variant_dirs: dict[str, Path], segments: set[str] | None):
    """-> per variant {segment: [(run_leads_df)...]}, and the list of (segment, variant, t_s)."""
    leads: dict[str, dict[str, list[pd.DataFrame]]] = {v: {} for v in variant_dirs}
    items: dict[str, list[tuple[str, float]]] = {}
    for var, root in variant_dirs.items():
        for run in sorted(p for p in Path(root).iterdir() if (p / "tracks.csv").is_file()):
            seg = segment_id(run.name)
            if seg is None or (segments and seg not in segments):
                continue
            tr = pd.read_csv(run / "tracks.csv")
            lead = lead_levels(tr)
            leads[var].setdefault(seg, []).append(lead)
            for t in onsets_of(tr):
                items.setdefault(seg, []).append((var, t))
    return leads, items


def pick_lead(leads: dict, order: list[str], seg: str, t: float) -> pd.DataFrame | None:
    for var in order:
        for lead in leads.get(var, {}).get(seg, []):
            if len(lead) and (np.abs(lead["video_ms"].to_numpy(float) - t * 1000.0) <= 500.0).any():
                return lead
    return None


def run(variant_dirs: dict[str, Path], out: Path, video_root: Path, ego_dir: Path, segments: set[str] | None,
        pre: float, post: float) -> pd.DataFrame:
    variants = list(variant_dirs)
    leads, items = collect(variant_dirs, segments)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seg in sorted(items):
        ego_p = Path(ego_dir) / f"a73_{seg}.csv"
        ego = pd.read_csv(ego_p) if ego_p.is_file() else None
        for c in merge_onsets(items[seg], variants):
            t = c["t_s"]
            oid = f"{seg}_{int(round(t * 1000)):07d}"
            fired = [v for v in variants if c["in"][v]]
            lead = pick_lead(leads, fired + [v for v in variants if v not in fired], seg, t)
            spd, mn, brake = ego_stats(ego, t)
            clip = Path("clips") / f"{oid}.mp4"
            make_clip(Path(video_root) / f"LaneTeach_{seg}.mp4", out / clip, t, pre, post, lead, ego)
            rows.append({"onset_id": oid, "segment": seg, "t_s": round(t, 3), "speed_kmh": spd,
                         "imu_min_along_3s": mn, "imu_brake_2ms2": brake,
                         **{f"in_{v}": c["in"][v] for v in variants}, "clip": clip.as_posix(),
                         "label": "", "threat_developed": "", "note": ""})
    cols = (["onset_id", "segment", "t_s", "speed_kmh", "imu_min_along_3s", "imu_brake_2ms2"]
            + [f"in_{v}" for v in variants] + ["clip", "label", "threat_developed", "note"])
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(out / "labels.csv", index=False)
    pd.DataFrame({"onset_id": sample_ids(df["onset_id"].tolist())}).to_csv(out / "sample20.csv", index=False)
    write_readme(out, variants, pre, post)
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", action="append", required=True, metavar="NAME=RUNSDIR")
    ap.add_argument("--video-root", type=Path, default=Path(DEFAULT_VIDEO_ROOT))
    ap.add_argument("--ego-dir", type=Path, default=Path(DEFAULT_EGO_DIR))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--segments", default=None)
    ap.add_argument("--pre", type=float, default=5.0)
    ap.add_argument("--post", type=float, default=5.0)
    a = ap.parse_args(argv)
    vd: dict[str, Path] = {}
    for s in a.variant:
        name, sep, d = s.partition("=")
        if not sep or not name or not d:
            ap.error(f"--variant needs NAME=RUNSDIR, got {s!r}")
        if name in vd:
            ap.error(f"duplicate variant {name}")
        vd[name] = Path(d)
    segs = {s for s in a.segments.split(",") if s} if a.segments else None
    df = run(vd, a.out, a.video_root, a.ego_dir, segs, a.pre, a.post)
    print(f"{len(df)} onsets -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
