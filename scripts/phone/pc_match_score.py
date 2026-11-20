"""Phone run vs the PC reference (app_fps_protocol_v1 amendment 9, frequency sweep): how close the phone objects, lead TTC and warnings
are to the best PC pipeline on the same clip frames, plus the thermal / frame-rate cost.

  python scripts/phone/pc_match_score.py --run RUN_DIR --pc PC_TRACKS.csv --from-s 316 --to-s 600 [--labels LABELS.json] --out OUT.json

PC reference: tracks.csv of pc_ttc_kitti.py --video (D1 teacher + ByteTrack + EKF-h + geometric corridor, sampled at 10 fps), same
columns as the phone tracks.csv, same image pixels (1920 x 1080 clip frames).

Object  for every PC frame inside [from, to) the phone tracks.csv frame nearest in video_ms (|dt| <= --max-dt-ms, else the PC frame is
        skipped and counted); vehicles = car / truck / bus / motorcycle, box height >= --min-h px on both sides, phone rows predicted or
        not (what the app uses between detector frames). Greedy IoU matching (largest first, IoU >= 0.5, any class):
        recall = matched / PC boxes, precision = matched / phone boxes; iou_mean over the matches.
Lead    frames where both have an is_lead row: same object when IoU >= 0.3 (lead_agree = share of PC-lead frames where the phone lead is the
        same object); TTC error |ttc_phone - ttc_pc| over the same-object frames where both TTCs exist and are <= 10 s: ttc_mae_s, ttc_p50_s.
Onsets  PC: level 0 -> >= 1 on the PC lead row sequence; phone: events.csv kind "warning" (video_ms of the metrics.csv frame at or after
        its t_ns). A phone onset within +-1 s of a PC onset matches it: onset_precision / onset_recall vs PC. With --labels (Claude's
        per-scene labels {"real": [[t0, t1], ...], "false": [[t0, t1], ...]}), phone onsets are also counted as real / false / unlabelled.
Rate    phone frames / s and detector frames / s (rows with predicted == 0) inside the window; lane results / s (lanes.csv).
Thermal max battery_temp_c and the worst thermal_status of thermal.csv over the whole run; summary.json fps_5_20min when present.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
from pathlib import Path

VEH = ("car", "truck", "bus", "motorcycle")
STATUS_ORDER = ["NONE", "LIGHT", "MODERATE", "SEVERE", "CRITICAL", "EMERGENCY", "SHUTDOWN"]


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _f(v):
    try:
        return float(v) if v not in ("", None) else None
    except ValueError:
        return None


def read_frames(path: Path) -> tuple[list[int], dict[int, list[dict]]]:
    """tracks.csv -> sorted video_ms list and {video_ms: rows}."""
    by: dict[int, list[dict]] = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            by.setdefault(int(float(r["video_ms"])), []).append(r)
    return sorted(by), by


def box(r) -> tuple[float, float, float, float]:
    return float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])


def vehicles(rows, min_h: float):
    return [r for r in rows if r["cls"] in VEH and float(r["y2"]) - float(r["y1"]) >= min_h]


def lead_of(rows):
    for r in rows:
        if r.get("is_lead") in ("1", "true", "True"):
            return r
    return None


def greedy_match(a_boxes, b_boxes, thr: float) -> list[float]:
    pairs = sorted(((iou(a, b), i, j) for i, a in enumerate(a_boxes) for j, b in enumerate(b_boxes)), reverse=True)
    ua, ub, out = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i in ua or j in ub:
            continue
        ua.add(i)
        ub.add(j)
        out.append(v)
    return out


def onsets_from_leads(ms: list[int], by: dict[int, list[dict]], lo: float, hi: float) -> list[float]:
    out, prev = [], 0
    for t in ms:
        ld = lead_of(by[t])
        lv = int(float(ld["level"])) if ld is not None and ld.get("level") not in ("", None) else 0
        if lv >= 1 and prev == 0 and lo <= t < hi:
            out.append(t / 1000.0)
        prev = 1 if lv >= 1 else 0
    return out


def phone_onsets(run: Path, lo: float, hi: float) -> list[float]:
    ev = run / "events.csv"
    if not ev.exists():
        return []
    with open(run / "metrics.csv", newline="") as fh:
        m = [(int(r["t_ns"]), float(r["video_ms"])) for r in csv.DictReader(fh)]
    tn = [x[0] for x in m]
    out = []
    with open(ev, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["kind"] != "warning":
                continue
            i = min(bisect.bisect_left(tn, int(r["t_ns"])), len(m) - 1)
            t = m[i][1]
            if lo <= t < hi:
                out.append(t / 1000.0)
    return out


def match_onsets(a: list[float], b: list[float], tol_s: float) -> int:
    used, n = set(), 0
    for x in a:
        best = min(((abs(x - y), j) for j, y in enumerate(b) if j not in used), default=None)
        if best is not None and best[0] <= tol_s:
            used.add(best[1])
            n += 1
    return n


def label_of(t: float, labels: dict) -> str:
    for k in ("real", "false"):
        for t0, t1 in labels.get(k, []):
            if t0 <= t <= t1:
                return k
    return "unlabelled"


def thermal(run: Path) -> dict:
    p = run / "thermal.csv"
    if not p.exists():
        return {"battery_temp_max_c": None, "worst_status": None}
    tmax, worst = None, "NONE"
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            t = _f(r.get("battery_temp_c"))
            if t is not None:
                tmax = t if tmax is None else max(tmax, t)
            s = r.get("thermal_status", "NONE")
            if s in STATUS_ORDER and STATUS_ORDER.index(s) > STATUS_ORDER.index(worst):
                worst = s
    return {"battery_temp_max_c": tmax, "worst_status": worst}


def rates(run: Path, ms: list[int], by: dict, lo: float, hi: float) -> dict:
    with open(run / "metrics.csv", newline="") as fh:
        m = [(int(r["t_ns"]), float(r["video_ms"])) for r in csv.DictReader(fh)]
    w = [x for x in m if lo <= x[1] < hi]
    span = (w[-1][0] - w[0][0]) / 1e9 if len(w) > 1 else None
    det = sum(1 for t in ms if lo <= t < hi and any(r.get("predicted") == "0" for r in by[t]))
    lane_n = 0
    lp = run / "lanes.csv"
    if lp.exists():
        with open(lp, newline="") as fh:
            lane_n = sum(1 for r in csv.DictReader(fh) if r.get("video_ms") and lo <= float(r["video_ms"]) < hi)
    return {"frame_hz": len(w) / span if span else None, "det_frame_hz": det / span if span else None,
            "lane_hz": lane_n / span if span else None, "window_wall_s": span}


def score(run: Path, pc: Path, lo_s: float, hi_s: float, max_dt_ms: float = 100.0, min_h: float = 24.0, labels: dict | None = None) -> dict:
    lo, hi = lo_s * 1000.0, hi_s * 1000.0
    p_ms, p_by = read_frames(run / "tracks.csv")
    c_ms, c_by = read_frames(pc)
    n_pc = n_ph = n_m = skipped = frames = 0
    ious, lead_frames, lead_same, ttc_err = [], 0, 0, []
    for t in c_ms:
        if not (lo <= t < hi):
            continue
        i = bisect.bisect_left(p_ms, t)
        cand = [p_ms[k] for k in (i - 1, i) if 0 <= k < len(p_ms)]
        if not cand:
            skipped += 1
            continue
        pt = min(cand, key=lambda x: abs(x - t))
        if abs(pt - t) > max_dt_ms:
            skipped += 1
            continue
        frames += 1
        cv, pv = vehicles(c_by[t], min_h), vehicles(p_by[pt], min_h)
        m = greedy_match([box(r) for r in cv], [box(r) for r in pv], 0.5)
        n_pc += len(cv)
        n_ph += len(pv)
        n_m += len(m)
        ious += m
        cl, pl = lead_of(c_by[t]), lead_of(p_by[pt])
        if cl is not None:
            lead_frames += 1
            if pl is not None and iou(box(cl), box(pl)) >= 0.3:
                lead_same += 1
                a, b = _f(pl.get("ttc_s")), _f(cl.get("ttc_s"))
                if a is not None and b is not None and 0 < a <= 10 and 0 < b <= 10:
                    ttc_err.append(abs(a - b))
    ttc_err.sort()
    pc_on = onsets_from_leads(c_ms, c_by, lo, hi)
    ph_on = phone_onsets(run, lo, hi)
    hit = match_onsets(ph_on, pc_on, 1.0)
    out = {
        "run": str(run), "window_s": [lo_s, hi_s], "pc_frames": frames, "pc_frames_skipped": skipped,
        "object": {"recall": n_m / n_pc if n_pc else None, "precision": n_m / n_ph if n_ph else None,
                   "iou_mean": sum(ious) / len(ious) if ious else None, "pc_boxes": n_pc, "phone_boxes": n_ph},
        "lead": {"pc_lead_frames": lead_frames, "lead_agree": lead_same / lead_frames if lead_frames else None,
                 "ttc_n": len(ttc_err), "ttc_mae_s": sum(ttc_err) / len(ttc_err) if ttc_err else None,
                 "ttc_p50_s": ttc_err[len(ttc_err) // 2] if ttc_err else None},
        "onsets": {"pc": pc_on, "phone": ph_on, "matched": hit,
                   "precision_vs_pc": hit / len(ph_on) if ph_on else None, "recall_vs_pc": hit / len(pc_on) if pc_on else None},
        "rate": rates(run, p_ms, p_by, lo, hi), "thermal": thermal(run),
        "params": {"max_dt_ms": max_dt_ms, "min_h_px": min_h, "pc": str(pc)},
    }
    if labels is not None:
        lab = [label_of(t, labels) for t in ph_on]
        real_scenes = labels.get("real", [])
        kept = sum(1 for t0, t1 in real_scenes if lo_s <= t0 < hi_s and any(t0 - 0.5 <= t <= t1 + 0.5 for t in ph_on))
        out["onsets"].update({"labels": lab, "false": lab.count("false"), "unlabelled": lab.count("unlabelled"),
                              "real_scenes_kept": kept, "real_scenes": sum(1 for t0, _ in real_scenes if lo_s <= t0 < hi_s)})
    s = run / "summary.json"
    if s.exists():
        out["summary_fps_5_20min"] = json.loads(s.read_text(encoding="utf-8")).get("fps_5_20min")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, action="append")
    ap.add_argument("--pc", required=True)
    ap.add_argument("--from-s", type=float, default=316.0)
    ap.add_argument("--to-s", type=float, default=600.0)
    ap.add_argument("--max-dt-ms", type=float, default=100.0)
    ap.add_argument("--min-h", type=float, default=24.0)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8")) if a.labels else None
    res = [score(Path(r), Path(a.pc), a.from_s, a.to_s, a.max_dt_ms, a.min_h, labels) for r in a.run]
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for r in res:
        print(json.dumps({"run": Path(r["run"]).name, "obj_R": r["object"]["recall"], "obj_P": r["object"]["precision"],
                          "lead_agree": r["lead"]["lead_agree"], "ttc_mae": r["lead"]["ttc_mae_s"], "onsets": r["onsets"]["phone"],
                          "rate": r["rate"], "thermal": r["thermal"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
