"""amendment 62: KLT in-box lateral motion diagnostic (offline, dev set only).

  python scripts/phone/klt_lateral.py --labels E:/week_runs/label_dev4/labels_owner_dev4.csv --s0 E:/week_runs/a61/replay_dev/S0 \
      --video-root E:/A73_raw/drive_20261004/raw/Movies/LaneTeach --calib-json E:/week_runs/a60/e1.json --out E:/week_runs/a62

Method is registered in docs/reports/app/app_fps_protocol_v1.json (amendment_62); this file only implements it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loso_eval as le  # noqa: E402

FRAME_TOL_MS = 40.0
ONSET_MATCH_S = 1.0
WINDOW_S = 1.0
SEEK_BACK_S = 0.3


# ------------------------------------------------------------------ pure functions
def pair_du(prev_gray, next_gray, box, shrink=0.10, max_corners=30, quality=0.01, min_dist=5, win=15, max_level=3,
            fb_max=1.0, min_inliers=5):
    """Median horizontal KLT displacement of the forward-backward inliers inside the shrunk box -> (du | None, n_inliers)."""
    h, w = prev_gray.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None, 0
    xa = int(round(max(0.0, x1 + shrink * bw)))
    xb = int(round(min(float(w), x2 - shrink * bw)))
    ya = int(round(max(0.0, y1 + shrink * bh)))
    yb = int(round(min(float(h), y2 - shrink * bh)))
    if xb - xa < 1 or yb - ya < 1:
        return None, 0
    mask = np.zeros((h, w), np.uint8)
    mask[ya:yb, xa:xb] = 255
    p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=max_corners, qualityLevel=quality, minDistance=min_dist, mask=mask)
    if p0 is None or len(p0) == 0:
        return None, 0
    lk = dict(winSize=(win, win), maxLevel=max_level)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, next_gray, p0, None, **lk)
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(next_gray, prev_gray, p1, None, **lk)
    if p1 is None or p0r is None:
        return None, 0
    fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
    ok = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < fb_max)
    n = int(ok.sum())
    if n < min_inliers:
        return None, n
    du = (p1 - p0).reshape(-1, 2)[ok, 0]
    return float(np.median(du)), n


def v_lat_klt(rows, dus, calib):
    """Sum of X increments (du * H / (mean y2 - v0)) / sum of dt of the used pairs; None if no pair used."""
    t = rows["t_s"].to_numpy(float)
    y2 = rows["y2"].to_numpy(float)
    dx = dt = 0.0
    used = 0
    for k, du in enumerate(dus):
        if du is None or k + 1 >= len(t):
            continue
        den = 0.5 * (y2[k] + y2[k + 1]) - calib["v0"]
        step = t[k + 1] - t[k]
        if den <= 2 or step <= 0:
            continue
        dx += du * calib["H"] / den
        dt += step
        used += 1
    return dx / dt if used else None


def v_lat_box(rows, calib):
    """Box-centre lateral speed -> (value | None, case in {"ls", "2pt", None})."""
    r = rows[rows["y2"].to_numpy(float) > calib["v0"] + 2]
    if len(r) < 2:
        return None, None
    t = r["t_s"].to_numpy(float)
    x = ((r["x1"].to_numpy(float) + r["x2"].to_numpy(float)) / 2 - calib["cx"]) * calib["H"] / (r["y2"].to_numpy(float) - calib["v0"])
    if len(r) >= 3:
        if np.ptp(t) <= 0:
            return None, None
        return float(np.polyfit(t, x, 1)[0]), "ls"
    if t[1] - t[0] <= 0:
        return None, None
    return float((x[1] - x[0]) / (t[1] - t[0])), "2pt"


def auc(pos, neg):
    """Mann-Whitney AUC P(pos > neg) + 0.5 P(tie); nan if either side is empty."""
    p = np.asarray(pos, float)
    n = np.asarray(neg, float)
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    d = p[:, None] - n[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


# ------------------------------------------------------------------ data
def group_of(label: str, threat: str) -> str:
    if label == "invalid":
        return "invalid"
    if label == "valid":
        return "valid_threat" if threat == "y" else "valid_no_threat"
    return "neutral"


def read_frames(video: Path, needed_ms: list[float]) -> dict[float, np.ndarray]:
    """{needed video_ms: gray frame} for frames within FRAME_TOL_MS; one seek, sequential reads."""
    out: dict[float, np.ndarray] = {}
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return out
    try:
        first, last = min(needed_ms), max(needed_ms)
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, first - SEEK_BACK_S * 1000.0))
        best: dict[float, tuple[float, np.ndarray]] = {}
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pos = cap.get(cv2.CAP_PROP_POS_MSEC)
            if pos > last + FRAME_TOL_MS:
                break
            if pos < first - FRAME_TOL_MS:
                continue
            near = [m for m in needed_ms if abs(pos - m) <= FRAME_TOL_MS]
            if not near:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for m in near:
                e = abs(pos - m)
                if m not in best or e < best[m][0]:
                    best[m] = (e, gray)
        out = {m: g for m, (_, g) in best.items()}
    finally:
        cap.release()
    return out


def stats(vals: list[float]) -> dict:
    a = np.abs(np.asarray(vals, float))
    return {"median_abs": float(np.median(a)) if len(a) else None, "p75_abs": float(np.percentile(a, 75)) if len(a) else None}


def num(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else x


def label_records(labels: pd.DataFrame, point: dict, runs: dict, calib_all: dict, video_root: Path):
    """Per label row (segments in time order, labels by t_s): yield (base, ctx).

    base = the klt_rows.csv row dict. ctx is None when the label has no matching lead onset, else a dict with
    rows (DataFrame t_s, ms, x1, y1, x2, y2 of the onset track over [t_on - 1 s, t_on]), dus (KLT median shift per consecutive pair,
    None = unusable; [] when fewer than 2 rows), onset (the onset lead row: x1, x2, y2, ttc_s, ...), t_on and calib.
    """
    for seg in sorted(labels["segment"].unique()):                 # segment ids are timestamps: sorted = time order
        lab = labels[labels["segment"] == seg].sort_values("t_s", kind="stable")
        onsets = [t for t, _ in point.get(seg, {}).get("onsets", [])]
        calib = calib_all.get(seg)
        tracks = None
        if seg in runs and calib is not None:
            need = ["video_ms", "track_id", "x1", "y1", "x2", "y2", "level", "is_lead"]
            tracks = pd.read_csv(runs[seg], usecols=lambda c: c in need or c == "ttc_s")
            missing = [c for c in need if c not in tracks.columns]
            if missing:
                raise ValueError(f"{runs[seg]} lacks columns {missing}")
            for c in tracks.columns:
                tracks[c] = pd.to_numeric(tracks[c], errors="coerce")
            tracks = tracks.dropna(subset=["video_ms", "track_id"])
        video = video_root / f"LaneTeach_{seg}.mp4"
        for i, lr in lab.iterrows():
            base = {"onset_id": f"{seg}_{int(i)}", "segment": seg, "t_s": lr["t_s"], "label": lr["label"],
                    "threat_developed": lr["threat_developed"], "group": group_of(lr["label"], lr["threat_developed"]),
                    "n_rows": 0, "n_pairs_used": 0, "median_inliers": None, "v_lat_klt": None, "v_lat_box": None,
                    "box_case": None, "ms_per_pair": None}
            if not onsets or tracks is None:
                base["box_case"] = "no_onset"
                yield base, None
                continue
            j = int(np.argmin(np.abs(np.asarray(onsets) - lr["t_s"])))
            if abs(onsets[j] - lr["t_s"]) > ONSET_MATCH_S:
                base["box_case"] = "no_onset"
                yield base, None
                continue
            t_on = onsets[j]
            at = tracks[(tracks["video_ms"] == round(t_on * 1000.0)) & (tracks["is_lead"] == 1)]
            if at.empty:
                at = tracks[(np.abs(tracks["video_ms"] - t_on * 1000.0) < 0.5) & (tracks["is_lead"] == 1)]
            if at.empty:
                base["box_case"] = "no_onset"
                yield base, None
                continue
            onset_row = at.sort_values("level", ascending=False, kind="stable").iloc[0]
            tid = onset_row["track_id"]
            tr = tracks[(tracks["track_id"] == tid) & (tracks["video_ms"] >= (t_on - WINDOW_S) * 1000.0 - 1e-6)
                        & (tracks["video_ms"] <= t_on * 1000.0 + 1e-6)]
            tr = tr.sort_values("video_ms", kind="stable").drop_duplicates("video_ms")
            rows = pd.DataFrame({"t_s": tr["video_ms"] / 1000.0, "ms": tr["video_ms"], "x1": tr["x1"], "y1": tr["y1"],
                                 "x2": tr["x2"], "y2": tr["y2"]}).reset_index(drop=True)
            base["n_rows"] = len(rows)
            if len(rows) >= 1:
                v, case = v_lat_box(rows, calib)
                base["v_lat_box"], base["box_case"] = v, case
            dus: list = []
            if len(rows) >= 2:
                frames = read_frames(video, [float(m) for m in rows["ms"]])
                inl, times = [], []
                for k in range(len(rows) - 1):
                    g0, g1 = frames.get(float(rows["ms"][k])), frames.get(float(rows["ms"][k + 1]))
                    if g0 is None or g1 is None:
                        dus.append(None)
                        continue
                    t0 = time.perf_counter()
                    du, n = pair_du(g0, g1, (rows["x1"][k], rows["y1"][k], rows["x2"][k], rows["y2"][k]))
                    times.append((time.perf_counter() - t0) * 1000.0)
                    dus.append(du)
                    if du is not None:
                        inl.append(n)
                base["v_lat_klt"] = v_lat_klt(rows, dus, calib)
                base["n_pairs_used"] = sum(d is not None for d in dus)
                base["median_inliers"] = float(np.median(inl)) if inl else None
                base["ms_per_pair"] = float(np.mean(times)) if times else None
            yield base, {"rows": rows, "dus": dus, "onset": onset_row, "t_on": t_on, "calib": calib}


def load_inputs(labels_path: Path, s0: Path, calib_json: Path) -> tuple[pd.DataFrame, dict, dict, dict]:
    """(labels, point, runs {segment: tracks.csv}, calib_all) as the klt_lateral / miss_distance_eval CLIs read them."""
    calib_all = json.loads(calib_json.read_text(encoding="utf-8"))["segments"]
    labels = le.load_labels([labels_path])
    point = le.load_point(s0)
    runs = {}
    for run in sorted(p for p in s0.iterdir() if (p / "tracks.csv").is_file()):
        m = le.SEG_RE.search(run.name)
        if m:
            runs[m.group(0)] = run / "tracks.csv"
    return labels, point, runs, calib_all


def miss_block(x_now: float, v: float | None, ttc: float | None, hw: float, ttc_cap: float = 4.0) -> bool:
    """amendment 63: True iff the predicted lateral trajectory X_c = x_now + v * min(ttc, ttc_cap) stays outside the corridor
    [-hw, hw] on the same side as x_now. v / ttc None or not finite -> False."""
    if v is None or ttc is None or not (math.isfinite(v) and math.isfinite(ttc) and math.isfinite(x_now)):
        return False
    xc = x_now + v * min(ttc, ttc_cap)
    return bool((x_now > hw and xc > hw) or (x_now < -hw and xc < -hw))


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--s0", type=Path, required=True)
    ap.add_argument("--video-root", type=Path, required=True)
    ap.add_argument("--calib-json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    labels, point, runs, calib_all = load_inputs(a.labels, a.s0, a.calib_json)
    out_rows = [base for base, _ in label_records(labels, point, runs, calib_all, a.video_root)]

    a.out.mkdir(parents=True, exist_ok=True)
    cols = ["onset_id", "segment", "t_s", "label", "threat_developed", "group", "n_rows", "n_pairs_used", "median_inliers",
            "v_lat_klt", "v_lat_box", "box_case", "ms_per_pair"]
    df = pd.DataFrame(out_rows, columns=cols)
    df.to_csv(a.out / "klt_rows.csv", index=False)

    res: dict = {"groups": {}}
    for g in ("invalid", "valid_threat", "valid_no_threat", "neutral"):
        sub = df[df["group"] == g]
        kv = sub["v_lat_klt"].dropna().tolist()
        bv = sub["v_lat_box"].dropna().tolist()
        res["groups"][g] = {"n": int(len(sub)), "no_onset": int((sub["box_case"] == "no_onset").sum()),
                            "klt": {"coverage": len(kv), **stats(kv)}, "box": {"coverage": len(bv), **stats(bv)}}

    inv, thr = df[df["group"] == "invalid"], df[df["group"] == "valid_threat"]
    both = lambda d: d.dropna(subset=["v_lat_klt", "v_lat_box"])
    ci, ct = both(inv), both(thr)
    res["auc"] = {
        "common": {"klt": num(auc(ci["v_lat_klt"].abs(), ct["v_lat_klt"].abs())),
                   "box": num(auc(ci["v_lat_box"].abs(), ct["v_lat_box"].abs())), "n_invalid": int(len(ci)), "n_threat": int(len(ct))},
        "klt_all": {"klt": num(auc(inv["v_lat_klt"].dropna().abs(), thr["v_lat_klt"].dropna().abs())),
                    "n_invalid": int(inv["v_lat_klt"].notna().sum()), "n_threat": int(thr["v_lat_klt"].notna().sum())}}
    res["median_inliers"] = num(float(df["median_inliers"].median())) if df["median_inliers"].notna().any() else None
    res["median_ms_per_pair"] = num(float(df["ms_per_pair"].median())) if df["ms_per_pair"].notna().any() else None

    ak, ab = res["auc"]["common"]["klt"], res["auc"]["common"]["box"]
    c1 = bool(ak is not None and ab is not None and ak >= ab + 0.05)
    c2 = bool(res["groups"]["invalid"]["klt"]["coverage"] >= 50)
    m_thr = res["groups"]["valid_threat"]["klt"]["median_abs"]
    c3 = bool(m_thr is not None and m_thr <= 0.5)
    res["decision"] = {
        "cond1_auc_klt_ge_auc_box_plus_0.05": c1, "cond2_klt_coverage_invalid_ge_50_of_62": c2,
        "cond3_median_abs_v_klt_valid_threat_le_0.5": c3,
        "values": {"auc_klt": ak, "auc_box": ab, "invalid_coverage": res["groups"]["invalid"]["klt"]["coverage"],
                   "invalid_total": res["groups"]["invalid"]["n"], "median_abs_v_klt_valid_threat": m_thr},
        "result": "GO" if (c1 and c2 and c3) else "NEGATIVE"}
    print(f"(1) AUC_klt >= AUC_box + 0.05 (common): {ak} vs {ab} -> {c1}")
    print(f"(2) KLT coverage of invalid onsets >= 50 of 62: {res['groups']['invalid']['klt']['coverage']} of {res['groups']['invalid']['n']} -> {c2}")
    print(f"(3) median |v_lat_klt| of valid threats <= 0.5 m/s: {m_thr} -> {c3}")
    (a.out / "klt.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
