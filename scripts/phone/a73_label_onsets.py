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


def parse_lanes(s) -> list[np.ndarray]:
    """lanes.csv `lanes` cell: lanes separated by `|`, each `x:y;x:y;...` (source px) -> list of (n, 2) float arrays."""
    if not isinstance(s, str) or not s.strip():
        return []
    out = []
    for lane in s.split("|"):
        pts = []
        for p in lane.split(";"):
            x, sep, y = p.partition(":")
            if sep:
                try:
                    pts.append((float(x), float(y)))
                except ValueError:
                    continue
        if pts:
            out.append(np.asarray(pts, float))
    return out


def pick_lanes_row(lanes: pd.DataFrame | None, t_ms: float):
    """Row with the largest video_ms <= t_ms (lanes run slower than frames); None if there is none."""
    if lanes is None or lanes.empty:
        return None
    ms = lanes["video_ms"].to_numpy(float)
    ok = np.flatnonzero(ms <= t_ms)
    if not len(ok):
        return None
    return lanes.iloc[int(ok[np.argmax(ms[ok])])]


def load_diag(run_dir: Path) -> dict:
    """Full tracks.csv + lanes.csv of one run folder, plus first video_ms of every track_id."""
    tr = pd.read_csv(run_dir / "tracks.csv")
    tr["video_ms"] = pd.to_numeric(tr["video_ms"], errors="coerce")
    tr = tr.dropna(subset=["video_ms"]).reset_index(drop=True)
    la = pd.read_csv(run_dir / "lanes.csv")
    la["video_ms"] = pd.to_numeric(la["video_ms"], errors="coerce")
    la = la.dropna(subset=["video_ms"]).reset_index(drop=True)
    first = tr.groupby("track_id")["video_ms"].min().to_dict()
    return {"tracks": tr, "lanes": la, "first_ms": first}


def nearest_tracks(tr: pd.DataFrame, t_ms: float, tol_ms: float = 100.0) -> pd.DataFrame:
    """All rows of the tracks.csv frame (video_ms) nearest to t_ms if |dt| <= tol_ms, else empty."""
    ms = tr["video_ms"].to_numpy(float)
    if not len(ms):
        return tr.iloc[0:0]
    i = int(np.argmin(np.abs(ms - t_ms)))
    if abs(ms[i] - t_ms) > tol_ms:
        return tr.iloc[0:0]
    return tr[tr["video_ms"] == ms[i]]


def lead_age_s(diag: dict, track_id, t_ms: float) -> float:
    f = diag["first_ms"].get(track_id)
    return np.nan if f is None else (t_ms - f) / 1000.0


def draw_diag_layers(frame: np.ndarray, diag: dict, t_s: float, lead_row, scale: float) -> str:
    """Lanes (yellow), vanishing point (cyan cross) and grey boxes of the non-lead tracks. Returns the lead info line."""
    h, w = frame.shape[:2]
    t_ms = t_s * 1000.0
    lr = pick_lanes_row(diag["lanes"], t_ms)
    n_lanes = "-"
    if lr is not None:
        for pl in parse_lanes(lr.get("lanes")):
            pts = np.round(pl * scale).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(frame, [pts], False, (0, 255, 255), 2, cv2.LINE_AA)
        vx, vy = pd.to_numeric(lr.get("vp_x"), errors="coerce"), pd.to_numeric(lr.get("vp_y"), errors="coerce")
        if np.isfinite(vx) and np.isfinite(vy):
            cx, cy = int(round(vx * scale)), int(round(vy * scale))
            cv2.line(frame, (cx - 6, cy), (cx + 6, cy), (255, 255, 0), 1, cv2.LINE_AA)
            cv2.line(frame, (cx, cy - 6), (cx, cy + 6), (255, 255, 0), 1, cv2.LINE_AA)
        nl = pd.to_numeric(lr.get("n_lanes"), errors="coerce")
        if np.isfinite(nl):
            n_lanes = str(int(nl))
    lead_id = lead_row.get("track_id") if lead_row is not None else None
    near = nearest_tracks(diag["tracks"], t_ms)
    for _, r in near.iterrows():
        if pd.to_numeric(r.get("is_lead"), errors="coerce") == 1 or (lead_id is not None and r.get("track_id") == lead_id):
            continue
        box = _box_px(r, w, h, scale)
        if box is None:
            continue
        cv2.rectangle(frame, box[:2], box[2:], (160, 160, 160), 1)
        cv2.putText(frame, str(r.get("track_id")), (box[0], max(10, box[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (200, 200, 200), 1, cv2.LINE_AA)
    if lead_row is None:
        return f"id=- age=- cls=- rng=- lanes={n_lanes}"
    age = lead_age_s(diag, lead_id, t_ms)
    rng = pd.to_numeric(lead_row.get("range_m"), errors="coerce")
    return (f"id={lead_id} age={'-' if not np.isfinite(age) else f'{age:.1f}'} cls={lead_row.get('cls', '')} "
            f"rng={'-' if not np.isfinite(rng) else f'{float(rng):.0f}'} lanes={n_lanes}")


def draw_overlay(frame: np.ndarray, row, t_s: float, speed_kmh: float, scale: float = 1.0,
                 info: str | None = None) -> np.ndarray:
    """Lead box (row may be None), text line and red border when level >= 1. Returns the frame (in place).
    scale = frame width / source video width (boxes are logged in source pixels). `info` = optional second text line."""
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
    if info:
        cv2.putText(frame, info, (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, info, (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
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
              ego: pd.DataFrame | None, diag: dict | None = None) -> int:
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
            info = draw_diag_layers(fr, diag, ts, row, ow / W) if diag is not None else None
            wr.write(draw_overlay(fr, row, ts, spd, ow / W, info))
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


DIAG_COLS = ["onset_id", "lead_track_id", "lead_age_s", "lead_cls", "lead_range_m", "lead_ttc_s", "closing_mps",
             "ego_speed_mps", "closing_minus_ego", "n_lanes_at_onset", "lead_box_cx", "lead_box_w", "lead_ids_1p5s"]


def find_diag_run(root: Path, seg: str) -> Path:
    """First run folder (sorted) of the segment under `root` that has tracks.csv and lanes.csv."""
    for p in sorted(Path(root).iterdir()):
        if segment_id(p.name) == seg and (p / "tracks.csv").is_file() and (p / "lanes.csv").is_file():
            return p
    raise FileNotFoundError(f"--diag: no run folder with tracks.csv + lanes.csv for segment {seg} under {root}")


def diag_features(oid: str, t: float, lead: pd.DataFrame | None, diag: dict, spd_kmh: float) -> dict:
    """One diag_features.csv row; `lead` = lead_levels() of the variant that fired."""
    nan = np.nan
    r = dict.fromkeys(DIAG_COLS, nan)
    r["onset_id"] = oid
    lr = pick_lanes_row(diag["lanes"], t * 1000.0)
    if lr is not None:
        r["n_lanes_at_onset"] = pd.to_numeric(lr.get("n_lanes"), errors="coerce")
    r["ego_speed_mps"] = spd_kmh / 3.6 if np.isfinite(spd_kmh) else nan
    if lead is None or not len(lead):
        r["lead_ids_1p5s"] = 0
        return r
    ms = lead["video_ms"].to_numpy(float)
    i = int(np.argmin(np.abs(ms - t * 1000.0)))
    row = lead.iloc[i]
    r["lead_track_id"] = row.get("track_id")
    r["lead_age_s"] = lead_age_s(diag, row.get("track_id"), t * 1000.0)
    r["lead_cls"] = row.get("cls", "")
    rng = pd.to_numeric(row.get("range_m"), errors="coerce")
    ttc = pd.to_numeric(row.get("ttc_s"), errors="coerce")
    r["lead_range_m"], r["lead_ttc_s"] = rng, ttc
    if np.isfinite(rng) and np.isfinite(ttc) and ttc > 0:
        r["closing_mps"] = float(rng) / float(ttc)
        r["closing_minus_ego"] = r["closing_mps"] - r["ego_speed_mps"]
    try:
        x1, x2 = float(row["x1"]), float(row["x2"])
        r["lead_box_cx"], r["lead_box_w"] = (x1 + x2) / 2.0, x2 - x1
    except (KeyError, TypeError, ValueError):
        pass
    win = lead[(ms >= t * 1000.0 - 1500.0) & (ms <= t * 1000.0)]
    r["lead_ids_1p5s"] = int(win["track_id"].nunique()) if "track_id" in win else 0
    return r


def run(variant_dirs: dict[str, Path], out: Path, video_root: Path, ego_dir: Path, segments: set[str] | None,
        pre: float, post: float, diag: bool = False, lanes_run: str | None = None,
        only: list[tuple[str, float]] | None = None) -> pd.DataFrame:
    """`only` (amendment 59): list of (segment, t_s); only the onset clusters within 1.0 s of one of them are cut."""
    variants = list(variant_dirs)
    if diag:
        lanes_run = lanes_run or variants[0]
        if lanes_run not in variant_dirs:
            raise ValueError(f"--lanes-run {lanes_run!r} is not a variant ({variants})")
    leads, items = collect(variant_dirs, segments)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    feats = []
    for seg in sorted(items):
        ego_p = Path(ego_dir) / f"a73_{seg}.csv"
        ego = pd.read_csv(ego_p) if ego_p.is_file() else None
        dg = load_diag(find_diag_run(variant_dirs[lanes_run], seg)) if diag else None
        for c in merge_onsets(items[seg], variants):
            t = c["t_s"]
            if only is not None and not any(s == seg and abs(t - ot) <= MERGE_S for s, ot in only):
                continue
            oid = f"{seg}_{int(round(t * 1000)):07d}"
            fired = [v for v in variants if c["in"][v]]
            lead = pick_lead(leads, fired + [v for v in variants if v not in fired], seg, t)
            spd, mn, brake = ego_stats(ego, t)
            clip = Path("clips") / f"{oid}.mp4"
            make_clip(Path(video_root) / f"LaneTeach_{seg}.mp4", out / clip, t, pre, post, lead, ego, dg)
            if diag:
                flead = pick_lead(leads, fired, seg, t)
                feats.append(diag_features(oid, t, flead, dg, spd))
            rows.append({"onset_id": oid, "segment": seg, "t_s": round(t, 3), "speed_kmh": spd,
                         "imu_min_along_3s": mn, "imu_brake_2ms2": brake,
                         **{f"in_{v}": c["in"][v] for v in variants}, "clip": clip.as_posix(),
                         "label": "", "threat_developed": "", "note": ""})
    cols = (["onset_id", "segment", "t_s", "speed_kmh", "imu_min_along_3s", "imu_brake_2ms2"]
            + [f"in_{v}" for v in variants] + ["clip", "label", "threat_developed", "note"])
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(out / "labels.csv", index=False)
    if diag:
        pd.DataFrame(feats, columns=DIAG_COLS).to_csv(out / "diag_features.csv", index=False)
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
    ap.add_argument("--diag", action="store_true", help="draw lanes/all tracks/lead info and write diag_features.csv")
    ap.add_argument("--lanes-run", default=None, metavar="VARIANT", help="variant whose run folders give lanes.csv/tracks.csv (default: first)")
    ap.add_argument("--only-csv", type=Path, default=None, help="csv with segment, t_s (e.g. loso_eval unlabelled.csv): cut only those onsets")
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
    if a.lanes_run and a.lanes_run not in vd:
        ap.error(f"--lanes-run {a.lanes_run!r} is not one of the variants {list(vd)}")
    only = None
    if a.only_csv is not None:
        oc = pd.read_csv(a.only_csv, dtype={"segment": str})
        only = [(str(s), float(t)) for s, t in zip(oc["segment"], oc["t_s"])]
    df = run(vd, a.out, a.video_root, a.ego_dir, segs, a.pre, a.post, a.diag, a.lanes_run, only)
    print(f"{len(df)} onsets -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
