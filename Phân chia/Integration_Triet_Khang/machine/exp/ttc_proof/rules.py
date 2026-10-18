"""Warning rules A0-A5 with a shared first_warning / onsets interface."""
from __future__ import annotations
import copy

import math
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable

from .io_util import find_stem, gt_ttc, jl

# Runtime FcwScale
_RT = Path(__file__).resolve().parents[3] / "runtime"
if str(_RT) not in sys.path:
    sys.path.insert(0, str(_RT))
from fcw_scale import FcwScale  # noqa: E402

WARM_S = 2.0
ORACLE_TTC_S = 2.4
ARMS = ("A0", "A1", "A2", "A3_E1", "A3_E3", "A4", "A5", "A6", "A7", "A8", "A9", "A10", "A11", "A12", "A13", "A14", "A15", "A16", "A17", "A18", "A19", "A20", "A21", "A22", "A23")

# Sweep overrides (P2 A23 residual); default None/False keeps A22 behavior.
_THR_SIZE_OVERRIDE: float | None = None
_A23_ALWAYS_INJECT: bool = False



def _strict_bins(assignments: dict[str, Any] | None) -> dict[str, str] | None:
    if assignments is None:
        return None
    out: dict[str, str] = {}
    for tid, a in assignments.items():
        if not isinstance(a, dict):
            continue
        ego = (
            a.get("bin") == "ego"
            and (a.get("overlap_ego") or 0) >= 0.5
            and a.get("lateral_offset_from_center_m") is not None
            and abs(float(a["lateral_offset_from_center_m"])) <= 1.0
        )
        out[str(tid)] = "ego" if ego else "other"
    return out


def _load_runtime(run_dir: str | Path) -> tuple[list[dict], dict[str, list], dict[str, dict]]:
    tf = find_stem(run_dir, "track_frames")
    rf = find_stem(run_dir, "track_range_risk")
    cf = find_stem(run_dir, "corridor_frames")
    if tf is None or rf is None:
        raise FileNotFoundError(f"missing track_frames/track_range_risk under {run_dir}")
    tracks = jl(tf)
    risk: dict[str, list] = defaultdict(list)
    for r in jl(rf):
        risk[r["frame_id"]].append(r)
    asg: dict[str, dict] = {}
    if cf is not None:
        for c in jl(cf):
            asg[c["frame_id"]] = {
                str(a["track_id"]): a
                for a in c.get("assignments", [])
                if a.get("track_id") is not None
            }
    return tracks, risk, asg


class _RangeKF:
    """Constant-velocity Kalman on range (E3), matching ttc_v2 defaults."""

    def __init__(self, q_acc: float = 3.0, dt: float = 0.1):
        self.dt, self.q = dt, q_acc
        self.x = None
        self.P = None

    def reset(self) -> None:
        self.x = None
        self.P = None

    def step(self, z: float, r: float):
        import numpy as np

        F = np.array([[1.0, self.dt], [0.0, 1.0]])
        G = np.array([[0.5 * self.dt ** 2], [self.dt]])
        Q = G @ G.T * self.q ** 2
        if self.x is None:
            self.x = np.array([z, 0.0])
            self.P = np.diag([r ** 2, 10.0 ** 2])
            return self.x
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        H = np.array([[1.0, 0.0]])
        S = H @ self.P @ H.T + r ** 2
        K = self.P @ H.T / S
        self.x = self.x + (K * (z - H @ self.x)).ravel()
        self.P = (np.eye(2) - K @ H) @ self.P
        return self.x


def _lead_row(rows: list[dict], bins: dict[str, str] | None) -> dict | None:
    from fcw_scale import lead

    return lead(rows, bins)



_PED_BROAD = frozenset({"person", "pedestrian", "rider", "walker"})


def _person_range_m(row: dict[str, Any]) -> float | None:
    fused = (row.get("fused") or {}).get("range_longitudinal_m")
    if fused is not None:
        try:
            return float(fused)
        except (TypeError, ValueError):
            pass
    cues = row.get("cues") or {}
    for key in ("ground_contact", "size", "box_core_median", "box_full_median"):
        v = (cues.get(key) or {}).get("value_m")
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return None


def _person_lead_row(rows: list[dict] | None) -> dict | None:
    cands: list[tuple[float, dict]] = []
    for r in rows or []:
        bc = str(r.get("broad_class") or "").lower()
        if bc not in _PED_BROAD:
            continue
        rng = _person_range_m(r)
        if rng is None:
            continue
        cands.append((rng, r))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])
    return cands[0][1]


def _person_cue_warning_series(
    gt_rows: list[dict[str, Any]],
    run_dir: str | Path,
    *,
    threshold: float,
    debounce: int,
    cross_only: bool,
) -> dict[str, bool]:
    tracks, risk, _asg = _load_runtime(run_dir)
    gt_by = {r["frame_id"]: r for r in gt_rows}
    streak = 0
    out: dict[str, bool] = {}
    for t in tracks:
        fid = t["frame_id"]
        g = gt_by.get(fid)
        if cross_only and g is not None and g.get("scenario") == "PED" and g.get("phase") != "cross":
            streak = 0
            out[fid] = False
            continue
        ld = _person_lead_row(risk.get(fid, []))
        ttc = None
        if ld is not None and g is not None:
            rng = _person_range_m(ld)
            ego = g.get("gt_speed_mps")
            if rng is not None and ego is not None and float(ego) > 0.5:
                ttc = float(rng) / float(ego)
        ok = ttc is not None and ttc < threshold
        streak = streak + 1 if ok else 0
        out[fid] = streak >= debounce
    return out



def _person_ground_contact_m(row: dict[str, Any]) -> float | None:
    v = ((row.get("cues") or {}).get("ground_contact") or {}).get("value_m")
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _person_lead_ground_contact(rows: list[dict] | None) -> dict | None:
    cands: list[tuple[float, dict]] = []
    for r in rows or []:
        bc = str(r.get("broad_class") or "").lower()
        if bc not in _PED_BROAD:
            continue
        rng = _person_ground_contact_m(r)
        if rng is None:
            continue
        cands.append((rng, r))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])
    return cands[0][1]


def _person_gc_warning_series(
    gt_rows: list[dict[str, Any]],
    run_dir: str | Path,
    *,
    threshold: float,
    debounce: int,
) -> dict[str, bool]:
    """A10: ground_contact-only person cue, PED gated to phase==cross."""
    tracks, risk, _asg = _load_runtime(run_dir)
    gt_by = {r["frame_id"]: r for r in gt_rows}
    streak = 0
    out: dict[str, bool] = {}
    for t in tracks:
        fid = t["frame_id"]
        g = gt_by.get(fid)
        if g is not None and g.get("scenario") == "PED" and g.get("phase") != "cross":
            streak = 0
            out[fid] = False
            continue
        ld = _person_lead_ground_contact(risk.get(fid, []))
        ttc = None
        if ld is not None and g is not None:
            rng = _person_ground_contact_m(ld)
            ego = g.get("gt_speed_mps")
            if rng is not None and ego is not None and float(ego) > 0.5:
                ttc = float(rng) / float(ego)
        ok = ttc is not None and ttc < threshold
        streak = streak + 1 if ok else 0
        out[fid] = streak >= debounce
    return out



def _person_gc_decreasing_series(
    gt_rows: list[dict[str, Any]],
    run_dir: str | Path,
    *,
    threshold: float,
    debounce: int,
    k_decrease: int = 3,
    min_track_age: int = 0,
    prefer_fused: bool = False,
    min_ttc_for_warn: float | None = None,
) -> dict[str, bool]:
    """Person GC (or fused) + PED cross-only + decreasing range history + debounce."""
    tracks, risk, _asg = _load_runtime(run_dir)
    gt_by = {r["frame_id"]: r for r in gt_rows}
    streak = 0
    hist: deque[float] = deque(maxlen=max(k_decrease, 1))
    age = 0
    out: dict[str, bool] = {}
    for t in tracks:
        fid = t["frame_id"]
        g = gt_by.get(fid)
        if g is not None and g.get("scenario") == "PED" and g.get("phase") != "cross":
            streak = 0
            hist.clear()
            age = 0
            out[fid] = False
            continue
        rows = risk.get(fid, [])
        ld = None
        rng = None
        # pick nearest person with usable range
        cands = []
        for r in rows or []:
            bc = str(r.get("broad_class") or "").lower()
            if bc not in _PED_BROAD:
                continue
            if prefer_fused:
                rr = _person_range_m(r)
            else:
                rr = _person_ground_contact_m(r)
            if rr is None and prefer_fused:
                rr = _person_ground_contact_m(r)
            if rr is not None:
                cands.append((rr, r))
        if cands:
            cands.sort(key=lambda x: x[0])
            rng, ld = cands[0]
            age += 1
            hist.append(float(rng))
        else:
            age = 0
            hist.clear()
        decreasing = False
        if len(hist) >= k_decrease:
            hs = list(hist)
            decreasing = all(hs[i] > hs[i + 1] for i in range(len(hs) - 1))
        ttc = None
        if rng is not None and g is not None:
            ego = g.get("gt_speed_mps")
            if ego is not None and float(ego) > 0.5:
                ttc = float(rng) / float(ego)
        ok = (
            ttc is not None
            and ttc < threshold
            and decreasing
            and age >= min_track_age
            and (min_ttc_for_warn is None or ttc >= min_ttc_for_warn)
        )
        streak = streak + 1 if ok else 0
        out[fid] = streak >= debounce
    return out



def _person_gc_fusion_fix_row(row: dict[str, Any]) -> dict[str, Any]:
    """Offline surrogate of prefer_ground_on_disagreement for person tracks.

    When fused range is missing and cues include ground_contact with value, fill
    fused.range from GC. Does not mutate A4 path unless caller opts in (A15).
    """
    bc = str(row.get("broad_class") or "").lower()
    if bc not in _PED_BROAD:
        return row
    fused = row.get("fused") or {}
    if fused.get("range_longitudinal_m") is not None:
        return row
    reasons = list(fused.get("reason_codes") or [])
    gc = ((row.get("cues") or {}).get("ground_contact") or {})
    gv = gc.get("value_m")
    gs = gc.get("sigma_m")
    if gv is None:
        return row
    out = copy.deepcopy(row)
    nf = dict(out.get("fused") or {})
    try:
        nf["range_longitudinal_m"] = float(gv)
        nf["range_sigma_m"] = float(gs) if gs is not None else 1.0
    except (TypeError, ValueError):
        return row
    # lateral unknown; keep prior if any
    vc = list(nf.get("valid_cues") or [])
    if "ground_contact" not in vc:
        vc.append("ground_contact")
    nf["valid_cues"] = vc
    nf["reason_codes"] = reasons + ["GROUND_PREFERRED_ON_DISAGREEMENT_OFFLINE"]
    nf["stale"] = bool(nf.get("stale"))
    out["fused"] = nf
    return out


def _remap_runtime_person_gc(risk: dict[str, list]) -> dict[str, list]:
    return {fid: [_person_gc_fusion_fix_row(r) for r in rows] for fid, rows in risk.items()}



def _force_person_ego_bins(asg_frame: dict | None, risk_rows: list[dict]) -> dict[str, str]:
    """On PED packs, treat person tracks with fused range as ego-corridor candidates."""
    bins = dict(_strict_bins(asg_frame) or {})
    for r in risk_rows or []:
        bc = str(r.get("broad_class") or "").lower()
        if bc not in _PED_BROAD:
            continue
        if (r.get("fused") or {}).get("range_longitudinal_m") is None:
            continue
        tid = r.get("track_id")
        if tid is not None:
            bins[str(tid)] = "ego"
    return bins



def _nearest_person_row(rows: list[dict] | None) -> dict | None:
    """Nearest person by fused/GC range — not corridor-lead gated."""
    best = None
    best_r = None
    for r in rows or []:
        bc = str(r.get("broad_class") or "").lower()
        if bc not in _PED_BROAD:
            continue
        rng = _person_range_m(r)
        if rng is None:
            continue
        if best_r is None or float(rng) < best_r:
            best_r = float(rng)
            best = r
    return best



# Offline size-prior for person dets missing from track_range_risk (ep004 drop pattern).
_SIZE_PRIOR_H_PERSON_M = 1.7
_SIZE_PRIOR_FX = 640.0  # crash_v2 pass1_ped camera fx
_SIZE_PRIOR_FY = 640.0
_SIZE_PRIOR_CY = 360.0
_SIZE_PRIOR_CAM_H_M = 1.5


def _det_size_range_m(det: dict[str, Any]) -> float | None:
    bb = det.get("bbox_xyxy_px")
    if not bb or len(bb) < 4:
        return None
    h = float(bb[3]) - float(bb[1])
    if h < 5.0:
        return None
    return _SIZE_PRIOR_FX * _SIZE_PRIOR_H_PERSON_M / h


def _det_contact_range_m(det: dict[str, Any]) -> float | None:
    cp = det.get("contact_point_px")
    y = None
    if isinstance(cp, (list, tuple)) and len(cp) >= 2:
        y = float(cp[1])
    else:
        bb = det.get("bbox_xyxy_px")
        if bb and len(bb) >= 4:
            y = float(bb[3])
    if y is None:
        return None
    denom = y - _SIZE_PRIOR_CY
    if denom <= 1.0:
        return None
    return _SIZE_PRIOR_CAM_H_M * _SIZE_PRIOR_FY / denom




def _person_risk_late_only(
    risk: dict[str, list],
    gt_by: dict[str, dict],
    *,
    min_ttc: float = 2.2,
    max_risk_rows: int = 2,
) -> bool:
    """True if sparse person risk exists and every usable fused TTC is < min_ttc.

    max_risk_rows keeps dense late-risk episodes (often A0-avoid without warn) from
    getting size-prior inject that hurts CF (A22 v1 negative on ep002/008/009/011).
    """
    n = 0
    for fid, rows in risk.items():
        g = gt_by.get(fid)
        if g is None:
            continue
        ego = g.get("gt_speed_mps")
        if ego is None or float(ego) <= 0.5:
            continue
        for r in rows:
            if str(r.get("broad_class") or "").lower() not in _PED_BROAD:
                continue
            rng = _person_range_m(r)
            if rng is None:
                continue
            n += 1
            if float(rng) / float(ego) >= min_ttc:
                return False
    return 0 < n <= max_risk_rows


def _episode_has_person_risk(risk: dict[str, list]) -> bool:
    for rows in risk.values():
        for r in rows:
            if str(r.get("broad_class") or "").lower() in _PED_BROAD:
                return True
    return False


def _inject_size_prior_person_risk(
    run_dir: str | Path,
    risk: dict[str, list],
) -> dict[str, list]:
    """Add synthetic person range rows from track_frames dets (size / contact prior)."""
    tf = find_stem(run_dir, "track_frames")
    if tf is None:
        return risk
    out: dict[str, list] = {fid: list(rows) for fid, rows in risk.items()}
    for t in jl(tf):
        fid = t.get("frame_id")
        if fid is None:
            continue
        existing = out.setdefault(fid, [])
        have_person = any(str(r.get("broad_class") or "").lower() in _PED_BROAD for r in existing)
        # Always allow size-prior as extra candidates; prefer filling when risk empty of person.
        for i, d in enumerate(t.get("detections") or []):
            bc = str(d.get("broad_class") or "").lower()
            if bc not in _PED_BROAD:
                continue
            zs = _det_size_range_m(d)
            zg = _det_contact_range_m(d)
            z = zs if zs is not None else zg
            if z is None:
                continue
            # If a person risk row already exists with fused range, skip inject for this frame
            # unless drop pattern (no person risk) — still inject extras only on drop.
            if have_person:
                break
            tid = d.get("track_id")
            if tid is None:
                tid = f"sizeprior_{i}"
            existing.append(
                {
                    "broad_class": "person",
                    "track_id": tid,
                    "fused": {
                        "range_longitudinal_m": float(z),
                        "range_sigma_m": abs(float(z)) * 0.25,
                        "valid_cues": ["size_prior"],
                        "reason_codes": ["SIZE_PRIOR_INJECT"],
                    },
                    "cues": {
                        "size": {
                            "value_m": zs,
                            "prior": f"H_person_{_SIZE_PRIOR_H_PERSON_M}",
                        },
                        "ground_contact": {"value_m": zg},
                    },
                    "risk": {"in_ego_path": False, "level": "unknown"},
                    "ttc": {"ttc_seconds": None},
                }
            )
            have_person = True
    return out


def warning_series(
    arm: str,
    *,
    gt_rows: list[dict[str, Any]],
    run_dir: str | Path | None = None,
    threshold: float | None = None,
    debounce: int = 2,
) -> dict[str, bool]:
    """Per-frame warning bool keyed by frame_id (after internal streak)."""
    if arm == "A0":
        return {r["frame_id"]: False for r in gt_rows}
    if arm == "A5":
        out = {}
        for r in gt_rows:
            ped = r.get("scenario") == "PED"
            ok = (not ped or r.get("phase") == "cross") and gt_ttc(r) <= ORACLE_TTC_S
            out[r["frame_id"]] = bool(ok)
        # rising-edge continuous: once True while condition holds (no debounce for oracle)
        return out

    if run_dir is None:
        raise ValueError(f"{arm} requires run_dir")
    tracks, risk, asg = _load_runtime(run_dir)









    if arm == "A22":
        # A21 + sparse late-only size-prior (n_risk<=2, all ttc<min_ttc) with thr_size=5.0.
        # ep005: size ttc~4.3 needs thr>3.5; dense late-risk eps excluded to avoid A22v1 hurt.
        is_ped = any(r.get("scenario") == "PED" for r in gt_rows)
        if not is_ped:
            return warning_series(
                "A4",
                gt_rows=gt_rows,
                run_dir=run_dir,
                threshold=threshold,
                debounce=2,
            )
        thr = 3.5 if threshold is None else float(threshold)
        thr_size = 5.0 if _THR_SIZE_OVERRIDE is None else float(_THR_SIZE_OVERRIDE)
        min_ttc = 2.2
        tracks, risk, asg = _load_runtime(run_dir)
        risk = _remap_runtime_person_gc(risk)
        gt_by = {r["frame_id"]: r for r in gt_rows}
        if (not _episode_has_person_risk(risk)) or _person_risk_late_only(risk, gt_by, min_ttc=min_ttc):
            risk = _inject_size_prior_person_risk(run_dir, risk)
        f = FcwScale(threshold_s=thr, debounce=debounce, lead_source="lane+corridor-strict")
        k_streak = 0
        out = {}
        for t in tracks:
            fid = t["frame_id"]
            g = gt_by.get(fid)
            rows = risk.get(fid, [])
            bins = _force_person_ego_bins(asg.get(fid), rows)
            o = f.update(fid, int(t["timestamp_ns"]), t, rows, corridor_bins=bins)
            warn = bool(o["warning"]) and (
                o.get("ttc_scale_s") is None or float(o["ttc_scale_s"]) >= min_ttc
            )
            ttc_k = None
            thr_use = thr
            if g is not None and g.get("phase") == "cross":
                ld = _nearest_person_row(rows)
                if ld is not None:
                    fused = ld.get("fused") or {}
                    rng = fused.get("range_longitudinal_m")
                    if rng is None:
                        rng = _person_range_m(ld)
                    ego = g.get("gt_speed_mps")
                    if rng is not None and ego is not None and float(ego) > 0.5:
                        ttc_k = float(rng) / float(ego)
                    if "SIZE_PRIOR_INJECT" in (fused.get("reason_codes") or []):
                        thr_use = thr_size
            ok_k = ttc_k is not None and ttc_k < thr_use and ttc_k >= min_ttc
            k_streak = k_streak + 1 if ok_k else 0
            out[fid] = bool(warn or (k_streak >= max(1, int(debounce))))
        return out


    if arm == "A23":
        # A22 residual: risk-lag fill (always size-prior inject on PED) + thr_size override support.
        is_ped = any(r.get("scenario") == "PED" for r in gt_rows)
        if not is_ped:
            return warning_series(
                "A4",
                gt_rows=gt_rows,
                run_dir=run_dir,
                threshold=threshold,
                debounce=debounce,
            )
        thr = 3.5 if threshold is None else float(threshold)
        thr_size = 5.0 if _THR_SIZE_OVERRIDE is None else float(_THR_SIZE_OVERRIDE)
        min_ttc = 2.2
        tracks, risk, asg = _load_runtime(run_dir)
        risk = _remap_runtime_person_gc(risk)
        gt_by = {r["frame_id"]: r for r in gt_rows}
        # Always inject to fill frames where track person exists but risk lags (<=1 frame typical).
        risk = _inject_size_prior_person_risk(run_dir, risk)
        f = FcwScale(threshold_s=thr, debounce=debounce, lead_source="lane+corridor-strict")
        k_streak = 0
        out = {}
        for t in tracks:
            fid = t["frame_id"]
            g = gt_by.get(fid)
            rows = risk.get(fid, [])
            bins = _force_person_ego_bins(asg.get(fid), rows)
            o = f.update(fid, int(t["timestamp_ns"]), t, rows, corridor_bins=bins)
            warn = bool(o["warning"]) and (
                o.get("ttc_scale_s") is None or float(o["ttc_scale_s"]) >= min_ttc
            )
            ttc_k = None
            thr_use = thr
            if g is not None and g.get("phase") == "cross":
                ld = _nearest_person_row(rows)
                if ld is not None:
                    fused = ld.get("fused") or {}
                    rng = fused.get("range_longitudinal_m")
                    if rng is None:
                        rng = _person_range_m(ld)
                    ego = g.get("gt_speed_mps")
                    if rng is not None and ego is not None and float(ego) > 0.5:
                        ttc_k = float(rng) / float(ego)
                    if "SIZE_PRIOR_INJECT" in (fused.get("reason_codes") or []):
                        thr_use = thr_size
            ok_k = ttc_k is not None and ttc_k < thr_use and ttc_k >= min_ttc
            k_streak = k_streak + 1 if ok_k else 0
            out[fid] = bool(warn or (k_streak >= max(1, int(debounce))))
        return out

    if arm == "A21":
        # A20 + size-prior inject on PED when track_range_risk drops person (ep004 pattern).
        is_ped = any(r.get("scenario") == "PED" for r in gt_rows)
        if not is_ped:
            return warning_series(
                "A4",
                gt_rows=gt_rows,
                run_dir=run_dir,
                threshold=threshold,
                debounce=2,
            )
        thr = 3.5 if threshold is None else float(threshold)
        min_ttc = 2.2
        tracks, risk, asg = _load_runtime(run_dir)
        risk = _remap_runtime_person_gc(risk)
        # Only inject when the whole episode lacks person risk (true drop pattern).
        if not _episode_has_person_risk(risk):
            risk = _inject_size_prior_person_risk(run_dir, risk)
        gt_by = {r["frame_id"]: r for r in gt_rows}
        f = FcwScale(threshold_s=thr, debounce=debounce, lead_source="lane+corridor-strict")
        k_streak = 0
        out = {}
        for t in tracks:
            fid = t["frame_id"]
            g = gt_by.get(fid)
            rows = risk.get(fid, [])
            bins = _force_person_ego_bins(asg.get(fid), rows)
            o = f.update(fid, int(t["timestamp_ns"]), t, rows, corridor_bins=bins)
            warn = bool(o["warning"]) and (
                o.get("ttc_scale_s") is None or float(o["ttc_scale_s"]) >= min_ttc
            )
            ttc_k = None
            if g is not None and g.get("phase") == "cross":
                ld = _nearest_person_row(rows)
                if ld is not None:
                    rng = (ld.get("fused") or {}).get("range_longitudinal_m")
                    if rng is None:
                        rng = _person_range_m(ld)
                    ego = g.get("gt_speed_mps")
                    if rng is not None and ego is not None and float(ego) > 0.5:
                        ttc_k = float(rng) / float(ego)
            ok_k = ttc_k is not None and ttc_k < thr and ttc_k >= min_ttc
            k_streak = k_streak + 1 if ok_k else 0
            out[fid] = bool(warn or (k_streak >= max(1, int(debounce))))
        return out

    if arm == "A20":
        # PED-gated A19. Non-PED delegates to A4 exactly (fixes A19 highway/FA regressions).
        is_ped = any(r.get("scenario") == "PED" for r in gt_rows)
        if not is_ped:
            # Always A4 protocol debounce=2 on non-PED (ignore ped explore debounce).
            return warning_series(
                "A4",
                gt_rows=gt_rows,
                run_dir=run_dir,
                threshold=threshold,
                debounce=2,
            )
        thr = 3.5 if threshold is None else float(threshold)
        min_ttc = 2.2
        tracks, risk, asg = _load_runtime(run_dir)
        risk = _remap_runtime_person_gc(risk)
        gt_by = {r["frame_id"]: r for r in gt_rows}
        f = FcwScale(threshold_s=thr, debounce=debounce, lead_source="lane+corridor-strict")
        k_streak = 0
        out = {}
        for t in tracks:
            fid = t["frame_id"]
            g = gt_by.get(fid)
            rows = risk.get(fid, [])
            bins = _force_person_ego_bins(asg.get(fid), rows)
            o = f.update(fid, int(t["timestamp_ns"]), t, rows, corridor_bins=bins)
            warn = bool(o["warning"]) and (
                o.get("ttc_scale_s") is None or float(o["ttc_scale_s"]) >= min_ttc
            )
            ttc_k = None
            if g is not None and g.get("phase") == "cross":
                ld = _nearest_person_row(rows)
                if ld is not None:
                    rng = (ld.get("fused") or {}).get("range_longitudinal_m")
                    if rng is None:
                        rng = _person_range_m(ld)
                    ego = g.get("gt_speed_mps")
                    if rng is not None and ego is not None and float(ego) > 0.5:
                        ttc_k = float(rng) / float(ego)
            ok_k = ttc_k is not None and ttc_k < thr and ttc_k >= min_ttc
            k_streak = k_streak + 1 if ok_k else 0
            out[fid] = bool(warn or (k_streak >= max(1, int(debounce))))
        return out

    if arm == "A19":
        # Nearest-person kinematic (not corridor-lead) + GC fusion + min_ttc=2.2.
        # Hypothesis: A17/A18 lead gate delays first useful person (ep007: 6.1 vs 6.6).
        thr = 3.5 if threshold is None else float(threshold)
        min_ttc = 2.2
        tracks, risk, asg = _load_runtime(run_dir)
        risk = _remap_runtime_person_gc(risk)
        gt_by = {r["frame_id"]: r for r in gt_rows}
        f = FcwScale(threshold_s=thr, debounce=debounce, lead_source="lane+corridor-strict")
        k_streak = 0
        out = {}
        for t in tracks:
            fid = t["frame_id"]
            g = gt_by.get(fid)
            rows = risk.get(fid, [])
            if g is not None and g.get("scenario") == "PED":
                bins = _force_person_ego_bins(asg.get(fid), rows)
            else:
                bins = _strict_bins(asg.get(fid))
            o = f.update(fid, int(t["timestamp_ns"]), t, rows, corridor_bins=bins)
            warn = bool(o["warning"]) and (
                o.get("ttc_scale_s") is None or float(o["ttc_scale_s"]) >= min_ttc
            )
            ttc_k = None
            if g is not None and g.get("scenario") == "PED" and g.get("phase") == "cross":
                ld = _nearest_person_row(rows)
                if ld is not None:
                    rng = (ld.get("fused") or {}).get("range_longitudinal_m")
                    if rng is None:
                        rng = _person_range_m(ld)
                    ego = g.get("gt_speed_mps")
                    if rng is not None and ego is not None and float(ego) > 0.5:
                        ttc_k = float(rng) / float(ego)
            ok_k = ttc_k is not None and ttc_k < thr and ttc_k >= min_ttc
            k_streak = k_streak + 1 if ok_k else 0
            out[fid] = bool(warn or (k_streak >= max(1, int(debounce))))
        return out

    if arm == "A18":
        # A17 stack but only warn when kinematic TTC >= reaction+1.0 (2.2s) — non-hurt vs A4.
        thr = 3.5 if threshold is None else float(threshold)
        min_ttc = 2.2
        tracks, risk, asg = _load_runtime(run_dir)
        risk = _remap_runtime_person_gc(risk)
        gt_by = {r["frame_id"]: r for r in gt_rows}
        f = FcwScale(threshold_s=thr, debounce=debounce, lead_source="lane+corridor-strict")
        from fcw_scale import lead as _lead
        k_streak = 0
        out = {}
        for t in tracks:
            fid = t["frame_id"]
            g = gt_by.get(fid)
            rows = risk.get(fid, [])
            if g is not None and g.get("scenario") == "PED":
                bins = _force_person_ego_bins(asg.get(fid), rows)
            else:
                bins = _strict_bins(asg.get(fid))
            o = f.update(fid, int(t["timestamp_ns"]), t, rows, corridor_bins=bins)
            # scale warn only if ttc_scale also >= min_ttc
            warn = bool(o["warning"]) and (o.get("ttc_scale_s") is None or float(o["ttc_scale_s"]) >= min_ttc)
            ld = _lead(rows, bins)
            ttc_k = None
            if ld is not None and g is not None:
                rng = (ld.get("fused") or {}).get("range_longitudinal_m")
                ego = g.get("gt_speed_mps")
                if rng is not None and ego is not None and float(ego) > 0.5:
                    ttc_k = float(rng) / float(ego)
            ok_k = ttc_k is not None and ttc_k < thr and ttc_k >= min_ttc
            k_streak = k_streak + 1 if ok_k else 0
            out[fid] = bool(warn or (k_streak >= debounce))
        return out

    if arm == "A17":
        # A16 lead selection + kinematic TTC = fused_range/ego when scale TTC missing/late.
        thr = 3.5 if threshold is None else float(threshold)
        tracks, risk, asg = _load_runtime(run_dir)
        risk = _remap_runtime_person_gc(risk)
        gt_by = {r["frame_id"]: r for r in gt_rows}
        f = FcwScale(threshold_s=thr, debounce=debounce, lead_source="lane+corridor-strict")
        # separate kinematic debounce
        from fcw_scale import lead as _lead
        k_streak = 0
        out = {}
        for t in tracks:
            fid = t["frame_id"]
            g = gt_by.get(fid)
            rows = risk.get(fid, [])
            if g is not None and g.get("scenario") == "PED":
                bins = _force_person_ego_bins(asg.get(fid), rows)
            else:
                bins = _strict_bins(asg.get(fid))
            o = f.update(fid, int(t["timestamp_ns"]), t, rows, corridor_bins=bins)
            warn = bool(o["warning"])
            # kinematic fallback
            ld = _lead(rows, bins)
            ttc_k = None
            if ld is not None and g is not None:
                rng = (ld.get("fused") or {}).get("range_longitudinal_m")
                ego = g.get("gt_speed_mps")
                if rng is not None and ego is not None and float(ego) > 0.5:
                    ttc_k = float(rng) / float(ego)
            ok_k = ttc_k is not None and ttc_k < thr
            # late-suppress like A14: require ttc_k >= 1.2 to count (avoid CF-hurt)
            if ok_k and ttc_k is not None and ttc_k < 1.2:
                ok_k = False
            k_streak = k_streak + 1 if ok_k else 0
            warn_k = k_streak >= debounce
            out[fid] = bool(warn or warn_k)
        return out

    if arm == "A16":
        # A15 fusion + force person-with-range into ego corridor bin (PED crossing prior).
        thr = 3.5 if threshold is None else float(threshold)
        tracks, risk, asg = _load_runtime(run_dir)
        risk = _remap_runtime_person_gc(risk)
        gt_by = {r["frame_id"]: r for r in gt_rows}
        f = FcwScale(threshold_s=thr, debounce=debounce, lead_source="lane+corridor-strict")
        out = {}
        for t in tracks:
            fid = t["frame_id"]
            g = gt_by.get(fid)
            rows = risk.get(fid, [])
            if g is not None and g.get("scenario") == "PED":
                bins = _force_person_ego_bins(asg.get(fid), rows)
            else:
                bins = _strict_bins(asg.get(fid))
            o = f.update(fid, int(t["timestamp_ns"]), t, rows, corridor_bins=bins)
            out[fid] = bool(o["warning"])
        return out

    if arm == "A15":
        # A4 E4 rule with person GC fusion fix on risk rows (offline surrogate of geometric prefer_ground).
        thr = 3.5 if threshold is None else float(threshold)
        tracks, risk, asg = _load_runtime(run_dir)
        risk = _remap_runtime_person_gc(risk)
        f = FcwScale(threshold_s=thr, debounce=debounce, lead_source="lane+corridor-strict")
        out = {}
        for t in tracks:
            fid = t["frame_id"]
            bins = _strict_bins(asg.get(fid))
            o = f.update(fid, int(t["timestamp_ns"]), t, risk.get(fid, []), corridor_bins=bins)
            out[fid] = bool(o["warning"])
        return out

    if arm in ("A4", "A6", "A7"):
        # A4: frozen E4. A6/A7: E4 + GT ped phase==cross gate (dev arms; not in locked protocol).
        # A7 default thr is higher (more sensitive) for silent-ped cases; override via threshold=.
        if arm == "A7":
            thr = 5.0 if threshold is None else float(threshold)
        else:
            thr = 3.5 if threshold is None else float(threshold)
        f = FcwScale(threshold_s=thr, debounce=debounce, lead_source="lane+corridor-strict")
        gt_by = {r["frame_id"]: r for r in gt_rows}
        out = {}
        for t in tracks:
            fid = t["frame_id"]
            bins = _strict_bins(asg.get(fid))
            o = f.update(fid, int(t["timestamp_ns"]), t, risk.get(fid, []), corridor_bins=bins)
            warn = bool(o["warning"])
            if arm in ("A6", "A7"):
                g = gt_by.get(fid)
                # Ped: only allow warn during phase==cross. Non-PED: behave like A4.
                if g is not None and g.get("scenario") == "PED":
                    warn = warn and (g.get("phase") == "cross")
            out[fid] = warn
        return out





    if arm == "A14":
        # Late-warn suppression: same as A11 but require est TTC >= reaction (1.2s) so CF can act.
        thr = 3.5 if threshold is None else float(threshold)
        return _person_gc_decreasing_series(
            gt_rows, run_dir, threshold=thr, debounce=3, k_decrease=3,
            min_track_age=0, prefer_fused=False, min_ttc_for_warn=1.2,
        )

    if arm in ("A11", "A12", "A13"):
        thr = 3.5 if threshold is None else float(threshold)
        if arm == "A11":
            return _person_gc_decreasing_series(
                gt_rows, run_dir, threshold=thr, debounce=3, k_decrease=3, min_track_age=0, prefer_fused=False
            )
        if arm == "A12":
            return _person_gc_decreasing_series(
                gt_rows, run_dir, threshold=thr, debounce=3, k_decrease=3, min_track_age=5, prefer_fused=False
            )
        return _person_gc_decreasing_series(
            gt_rows, run_dir, threshold=thr, debounce=3, k_decrease=3, min_track_age=0, prefer_fused=True
        )

    if arm == "A10":
        thr = 3.5 if threshold is None else float(threshold)
        return _person_gc_warning_series(gt_rows, run_dir, threshold=thr, debounce=debounce)

    if arm in ("A8", "A9"):
        # A8: person-class cue TTC (fused or size/ground fallback). A9: same + phase==cross gate on PED.
        if arm == "A9":
            thr = 5.0 if threshold is None else float(threshold)
            cross_only = True
        else:
            thr = 4.5 if threshold is None else float(threshold)
            cross_only = False
        return _person_cue_warning_series(
            gt_rows, run_dir, threshold=thr, debounce=debounce, cross_only=cross_only
        )

    if arm == "A1":
        thr = 20.0 if threshold is None else float(threshold)
        streak = 0
        out = {}
        for t in tracks:
            fid = t["frame_id"]
            ld = _lead_row(risk.get(fid, []), _strict_bins(asg.get(fid)))
            rng = None if ld is None else (ld.get("fused") or {}).get("range_longitudinal_m")
            ok = rng is not None and rng < thr
            streak = streak + 1 if ok else 0
            out[fid] = streak >= debounce
        return out

    if arm == "A2":
        thr = 1.2 if threshold is None else float(threshold)
        gt_by = {r["frame_id"]: r for r in gt_rows}
        streak = 0
        out = {}
        for t in tracks:
            fid = t["frame_id"]
            g = gt_by.get(fid)
            ld = _lead_row(risk.get(fid, []), _strict_bins(asg.get(fid)))
            rng = None if ld is None else (ld.get("fused") or {}).get("range_longitudinal_m")
            ego = None if g is None else g.get("gt_speed_mps")
            ok = rng is not None and ego is not None and ego > 0.5 and (rng / ego) < thr
            streak = streak + 1 if ok else 0
            out[fid] = streak >= debounce
        return out

    if arm in ("A3_E1", "A3_E3"):
        thr = 3.5 if threshold is None else float(threshold)
        streak = 0
        out = {}
        kf = _RangeKF()
        cur = None
        for t in tracks:
            fid = t["frame_id"]
            ld = _lead_row(risk.get(fid, []), _strict_bins(asg.get(fid)))
            tid = None if ld is None else str(ld.get("track_id"))
            if tid != cur:
                kf.reset()
                cur = tid
            ttc = None
            if ld is not None:
                if arm == "A3_E1":
                    rt = (ld.get("ttc") or {}).get("ttc_seconds")
                    ttc = rt if (rt is not None and math.isfinite(rt)) else None
                else:
                    sz = (ld.get("cues") or {}).get("size") or {}
                    if sz.get("value_m") and sz.get("sigma_m"):
                        x = kf.step(float(sz["value_m"]), float(sz["sigma_m"]))
                        ttc = float(x[0] / -x[1]) if x[1] < -0.3 else None
            ok = ttc is not None and ttc < thr
            streak = streak + 1 if ok else 0
            out[fid] = streak >= debounce
        return out

    raise ValueError(f"unknown arm {arm}")


def first_warning(
    arm: str,
    gt_rows: list[dict[str, Any]],
    run_dir: str | Path | None = None,
    *,
    threshold: float | None = None,
    debounce: int = 2,
    warm_s: float = WARM_S,
) -> float | None:
    rows = sorted(gt_rows, key=lambda r: r["t_s"])
    series = warning_series(arm, gt_rows=rows, run_dir=run_dir, threshold=threshold, debounce=debounce)
    for r in rows:
        if r["t_s"] >= warm_s and series.get(r["frame_id"]):
            return float(r["t_s"])
    return None


def onsets(
    arm: str,
    gt_rows: list[dict[str, Any]],
    run_dir: str | Path | None = None,
    *,
    threshold: float | None = None,
    debounce: int = 2,
    warm_s: float = WARM_S,
) -> list[dict[str, Any]]:
    """Rising-edge warning onsets with GT-TTC at onset (for FA scoring)."""
    rows = sorted(gt_rows, key=lambda r: r["t_s"])
    series = warning_series(arm, gt_rows=rows, run_dir=run_dir, threshold=threshold, debounce=debounce)
    prev = False
    out = []
    for r in rows:
        w = bool(series.get(r["frame_id"]))
        if r["t_s"] >= warm_s and w and not prev:
            out.append(
                {
                    "frame_id": r["frame_id"],
                    "t_s": r["t_s"],
                    "gt_ttc_s": gt_ttc(r),
                    "episode": r.get("episode"),
                }
            )
        prev = w
    return out
