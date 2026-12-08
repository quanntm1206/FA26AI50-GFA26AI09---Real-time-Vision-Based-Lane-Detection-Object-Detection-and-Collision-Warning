"""v12 improvement ladder, depth rungs D0-D4 (+ the track-level D5) from ONE function, callable on any dataset (KITTI now, nuScenes later).

    from dtt.v12 import ladder as LD
    P = LD.fit_params(pop, ybox, det, cfg, d3=..., d4=...)        # fit on KITTI train only (see scripts/111_v12_kitti_select.py)
    P = LD.self_calibrate(P, det_new)                             # label-free per-camera offsets / VP bias on the new camera (optional)
    out = LD.depth_rungs(b, P)                                    # {'D0': (z, sigma_log), ..., 'D4': (z, sigma_log)}
    trk = LD.TrackDepth(ekf_params, kappa, floor)                 # D5, one instance per track, frames in time order
    trk.step(t, w, h, z_hint, z_d4, sigma_d4) -> dict(z=filtered depth, r=1/TTC, ...)

INPUT SCHEMA of `b` (pandas.DataFrame, one row per object / detection; z in metres, everything else pixels):
    x1, y1, x2, y2   box corners (xyxy), float
    cls              prior class name in CLASSES ('Car','Van','Truck','Tram','Pedestrian','Cyclist'); detector classes are mapped by the caller
    fx, fy, cx, cy   intrinsics of the image the box lives in
    img_w, img_h     image size
    horizon_row      D3 horizon of the frame (row, float; NaN / column missing = no lane horizon -> fall back to cy, i.e. D2); the RAW
                     (temporally filtered) vanishing-point row from dtt.v12.horizon, the per-camera bias is subtracted inside
    camera           optional camera key (default camera_key(fy, cy))
Track input of D5: per frame (t [s], box w, h [px], z_hint [m], z_d4, sigma_d4 [log units]) of one track.

RUNGS (each changes one thing vs the previous):
    D0  Z = fy * H0[cls] / h                      H0 = textbook heights (config prior_fixed_h)
    D1  Z = fy * H1[cls] / h                      H1 = V2-M height prior fitted on the NEAREST face (z_near) of the fit set
    D2  FUc: inverse-variance (log) fusion of D1 and the ground-plane cue fy*cam_h/(y2 - cy), camera offset self-calibrated label-free;
        ground cue invalid when the box bottom is within `gp_bottom_edge_px` of the image bottom (v6 rule)
    D3  D2 with the horizon row of the frame from the lane vanishing point (per-camera bias removed); cy where no valid VP
    D4  D3 with truncation-aware cue std (dtt.v12.truncation: top / bottom contact inflates or drops the height cue, bottom contact
        drops the ground cue, optional width cue Z = fx * W1[cls] / w for boxes whose height is cut); cue bias / sigma fitted on clean boxes
    D5  per-track EKF on ln Z (dtt.v11.ttc_depth.HybridEKF): the D4 depth is the depth measurement, the box scale (height) the second one
Each rung also returns sigma_log: std of ln Z of the fusion, 1/sqrt(sum 1/sigma_i^2)."""

import math

import numpy as np
import pandas as pd

from ..fusion import corrected, fit_cue, sigma as cue_sigma
from ..v6 import camera_key
from ..v11.ttc_depth import HybridEKF, meas_sigma
from . import truncation as TR

CLASSES = ["Car", "Van", "Truck", "Tram", "Pedestrian", "Cyclist"]
MODES = {  # rung -> (horizon source, truncation-aware)
    "D2": ("cy", False),
    "D3": ("lane", False),
    "D4": ("lane", True),
}
MIN_DETS_PER_CAMERA = 200  # B5: v6 FUc rule (offset 0 below this many usable detections), protocols/protocol_v11.json methods.FUc
MIN_BOX_H_PX = 25.0  # B5: detections used for the camera offset need a box at least this tall (config filter.min_box_h_px)


def _lookup(table: dict, cls) -> np.ndarray:
    return np.array([table.get(c, np.nan) for c in cls], float)


def _cam(b) -> np.ndarray:
    return np.asarray(b["camera"]) if "camera" in b else camera_key(b["fy"], b["cy"])


def _col(b, name, default=np.nan):
    return b[name].to_numpy(float) if name in b else np.full(len(b), default)


def horizon_of(b, P, source: str) -> np.ndarray:
    """Horizon row per box: image cy (source 'cy') or the frame's lane VP minus the camera bias, cy where the VP is missing."""
    cy = _col(b, "cy")
    if source == "cy":
        return cy
    hr = _col(b, "horizon_row")
    bias = np.array([P["bias"].get(str(k), 0.0) for k in _cam(b)])
    return np.where(np.isfinite(hr), hr - bias, cy)


def cue_arrays(b, P, mode: str) -> dict:
    """Raw cue distances of rows b for 'D2' | 'D3' | 'D4': zh (height), zgp (ground, offset-corrected), zw (width, D4 only), flags."""
    src, trunc = MODES[mode]
    if mode == "D4":
        src = P.get("d4_horizon", src)  # D4 builds on D3 only if D3 was kept (selection result); else on the D2 horizon
    M = P["modes"][mode]
    fy, fx = _col(b, "fy"), _col(b, "fx")
    h = np.maximum(_col(b, "y2") - _col(b, "y1"), 1.0)
    w = np.maximum(_col(b, "x2") - _col(b, "x1"), 1.0)
    cls = b["cls"].to_numpy()
    zh = fy * _lookup(P["H1"], cls) / h
    dy = _col(b, "y2") - horizon_of(b, P, src)
    ok = dy > P["gp_min_px"]
    zgp = np.where(ok, fy * P["cam_h"] / np.where(ok, dy, 1.0), np.nan)
    corr = np.exp(-np.array([M["offsets"].get(str(k), 0.0) for k in _cam(b)]))
    zgp = zgp * corr
    flags = TR.touch_flags(
        _col(b, "x1"),
        _col(b, "y1"),
        _col(b, "x2"),
        _col(b, "y2"),
        _col(b, "img_w"),
        _col(b, "img_h"),
        M["d4"]["margin_px"] if trunc else 0.0,
    )
    if not trunc:  # v6 rule: ground cue invalid when the box bottom is within gp_bottom_edge_px of the image bottom
        zgp = np.where(
            _col(b, "y2") >= _col(b, "img_h") - P["gp_bottom_edge_px"], np.nan, zgp
        )
    zw = np.full(len(h), np.nan)
    if trunc and M["d4"]["use_width"]:
        zw = fx * _lookup(P["W1"], cls) / w
    return dict(zh=zh, zgp=zgp, zw=zw, flags=flags)


def term(z, plist: list, grp=None):
    """(bias-corrected Z, sigma_log) of one cue; plist[g] = fit_cue params of group g (a single list entry repeated = no groups)."""
    z = np.asarray(z, float)
    gid = np.zeros(len(z), int) if grp is None else np.asarray(grp)
    zc, s = np.full(z.shape, np.nan), np.full(z.shape, np.nan)
    for g, p in enumerate(plist):
        m = gid == g
        if m.any():
            zc[m] = corrected(z[m], p)
            ok = np.isfinite(zc[m]) & (zc[m] > 0)
            s[m] = cue_sigma(np.where(ok, zc[m], 1.0), p)
    return zc, s


def fuse(terms: list, mults: list):
    """Inverse-variance fusion in log space of terms [(zc, sigma)] with per-object sigma multipliers (inf / NaN z = cue absent).
    Returns (Z, sigma_log); where every cue is absent Z = NaN."""
    n = len(np.asarray(terms[0][0]))
    num, den = np.zeros(n), np.zeros(n)
    for (zc, s), m in zip(terms, mults):
        m = np.asarray(m, float)
        ok = np.isfinite(zc) & (zc > 0) & np.isfinite(m) & np.isfinite(s)
        w = np.where(ok, 1.0 / (np.where(ok, s, 1.0) * np.where(ok, m, 1.0)) ** 2, 0.0)
        num += w * np.log(np.where(ok, zc, 1.0))
        den += w
    good = den > 0
    return np.where(good, np.exp(num / np.where(good, den, 1.0)), np.nan), np.where(good, 1.0 / np.sqrt(np.where(good, den, 1.0)), np.nan)


def mode_depth(b, P, mode: str):
    """(Z, sigma_log, cue dict) of rung D2 / D3 / D4 for rows b."""
    c = cue_arrays(b, P, mode)
    M = P["modes"][mode]
    C = M["cues"]
    n = len(c["zh"])
    if MODES[mode][1]:
        mu = TR.cue_multipliers(c["flags"], M["d4"])
        grp = TR.groups(c["flags"]) if M["d4"]["recal"] else None
        ph = [C["v2m"], C.get("v2m_side", C["v2m"]), C.get("v2m_cut", C["v2m"])]
    else:
        mu = dict(h=np.ones(n), gp=np.ones(n), w=np.full(n, np.inf))
        grp, ph = None, [C["v2m"]]
    th, tg = term(c["zh"], ph, grp), term(c["zgp"], [C["gpc"]])
    tw = term(c["zw"], [C.get("wid", C["v2m"])])
    z, s = fuse([th, tg, tw], [mu["h"], mu["gp"], mu["w"]])
    bad = ~np.isfinite(z)  # every cue dropped: keep the height cue so that a depth is always returned
    if bad.any():
        z = np.where(bad, th[0], z)
        s = np.where(bad, th[1] * np.where(np.isfinite(mu["h"]), mu["h"], 1.0), s)
    return z, s, c


def depth_rungs(b: pd.DataFrame, P: dict, rungs=("D0", "D1", "D2", "D3", "D4")) -> dict:
    """{rung: (Z [m], sigma_log)} for D0..D4 on the rows of b (schema in the module docstring)."""
    out = {}
    fy = b["fy"].to_numpy(float)
    h = np.maximum((b["y2"] - b["y1"]).to_numpy(float), 1.0)
    cls = b["cls"].to_numpy()
    if "D0" in rungs:
        out["D0"] = (fy * _lookup(P["H0"], cls) / h, np.full(len(b), np.nan))
    if "D1" in rungs:
        out["D1"] = (fy * _lookup(P["H1"], cls) / h, np.full(len(b), np.nan))
    for m in ("D2", "D3", "D4"):
        if m in rungs:
            z, s, _ = mode_depth(b, P, m)
            out[m] = (z, s)
    return out


# ------------------------------------------------------------------ fitting (fit set = KITTI train only; the caller decides the rows)
def class_prior(df: pd.DataFrame, ref_col: str, size_col: str, f_col: str) -> dict:
    """median over rows of ref * size_px / f per class (size = box_h with fy: V2-M height prior; box_w with fx: width prior)."""
    v = df[ref_col] * df[size_col] / df[f_col]
    return v.groupby(df["type"]).median().astype(float).to_dict()


def camera_offsets(
    det: pd.DataFrame,
    P,
    mode: str,
    min_dets=MIN_DETS_PER_CAMERA,
    min_box_h=MIN_BOX_H_PX,
) -> dict:
    """camera -> median log(ground cue / V2-M) over its detections (label-free). Camera with < min_dets usable detections: 0."""
    d = det.reset_index(drop=True)
    Pz = dict(
        P, modes={mode: dict(P["modes"][mode], offsets={})}
    )  # raw ground cue (offset 0)
    c = cue_arrays(d, Pz, mode)
    use = (d["y2"] - d["y1"]).to_numpy(float) >= min_box_h
    if MODES[mode][1]:
        use &= (
            c["flags"][:, 2:].sum(1) == 0
        )  # D4: neither the V2-M reference nor the ground cue is cut
    e = np.log(c["zgp"] / c["zh"])
    e = np.where(use, e, np.nan)
    key = np.asarray(_cam(d))
    out = {}
    for k in np.unique(key):
        v = e[key == k]
        out[str(k)] = (
            float(np.nanmedian(v)) if np.isfinite(v).sum() >= min_dets else 0.0
        )
    return out


def vp_biases(det_or_frames: pd.DataFrame) -> dict:
    """camera -> median(horizon_row - cy) over the label-free frames of that camera (column horizon_row; one row per frame is enough)."""
    key = np.asarray(_cam(det_or_frames))
    d = det_or_frames["horizon_row"].to_numpy(float) - det_or_frames["cy"].to_numpy(
        float
    )
    return {
        str(k): (
            float(np.nanmedian(d[key == k])) if np.isfinite(d[key == k]).any() else 0.0
        )
        for k in np.unique(key)
    }


def fit_params(
    pop, ybox, det, cfg, d3: dict, d4: dict, frames: pd.DataFrame = None, d4_horizon: str = "lane", ybox_all: pd.DataFrame = None
) -> dict:
    """All ladder parameters from KITTI TRAIN rows.
    pop   GT-box fit rows (columns type, box_h, box_w, fx, fy, z_near): class priors H1 / W1
    ybox  YOLO-matched fit rows (x1..y2, cls, fx, fy, cx, cy, img_w, img_h, horizon_row, z_ref): cue bias / sigma(Z)
    det   all detections of the fit frames (label-free; same columns without z_ref): camera offsets
    frames  one row per fit frame (cy, fy, horizon_row): per-camera VP bias (D3 / D4); omitted -> bias 0
    ybox_all  like ybox but WITHOUT the truncation filter of the fit population (all truncation levels): groups of truncated boxes (D4)
    d3    dict(bias_correct=bool, + gate params used by the caller);  d4  truncation params (dtt.v12.truncation.DEFAULT keys)"""
    v6 = cfg["v6"]
    H1 = class_prior(pop, "z_near", "box_h", "fy")
    W1 = class_prior(pop, "z_near", "box_w", "fx")
    d4 = dict(TR.DEFAULT, **d4)
    P = dict(
        H0=dict(cfg["prior_fixed_h"]),
        H1=H1,
        W1=W1,
        cam_h=float(cfg["camera_height_m"]),
        gp_min_px=float(cfg["gp_min_px"]),
        gp_bottom_edge_px=float(v6["gp_bottom_edge_px"]),
        bias={},
        modes={},
        d3=dict(d3),
        d4_horizon=d4_horizon,  # 'lane': D4 builds on D3; 'cy': D3 was not kept, D4 builds on D2
    )
    if d3.get("bias_correct") and frames is not None:
        P["bias"] = vp_biases(frames)
    bins, smin = v6["sigma_z_bins_m"], v6["sigma_min"]
    z_ref = ybox["z_ref"].to_numpy(float)
    for mode, (src, trunc) in MODES.items():
        P["modes"][mode] = dict(offsets={}, cues={}, d4=dict(d4))
        P["modes"][mode]["offsets"] = camera_offsets(det, P, mode)
        c = cue_arrays(ybox, P, mode)
        rel = (
            TR.reliable_masks(c["flags"])
            if trunc
            else dict(
                h=np.ones(len(ybox), bool),
                gp=np.ones(len(ybox), bool),
                w=np.ones(len(ybox), bool),
            )
        )
        cues = {
            "v2m": fit_cue(
                c["zh"][rel["h"]], z_ref[rel["h"]], bins, smin, fix_bias=0.0
            ),  # V2-M is the baseline: bias fixed to 0
            "gpc": fit_cue(c["zgp"][rel["gp"]], z_ref[rel["gp"]], bins, smin),
        }
        if trunc and (d4["recal"] or d4["use_width"]):
            ya = ybox_all if ybox_all is not None else ybox
            ca, za = cue_arrays(ya, P, mode), ya["z_ref"].to_numpy(float)
            g = TR.groups(ca["flags"])
            L, R, T, B = (ca["flags"][:, i] for i in range(4))
            MIN_G = 30  # B5: smallest group that gets its own bias / sigma(Z); below it the clean parameters are kept
            if d4["recal"]:
                for name, gid in (("v2m_side", TR.SIDE), ("v2m_cut", TR.CUT)):
                    if (g == gid).sum() >= MIN_G:
                        cues[name] = fit_cue(ca["zh"][g == gid], za[g == gid], bins, smin)
            if d4["use_width"]:
                m = (T | B) & ~(L | R)
                if m.sum() >= MIN_G:
                    cues["wid"] = fit_cue(ca["zw"][m], za[m], bins, smin)
                else:
                    P["modes"][mode]["d4"]["use_width"] = False
        P["modes"][mode]["cues"] = cues
    return P


def self_calibrate(
    P: dict,
    det: pd.DataFrame,
    frames: pd.DataFrame = None,
    min_dets=MIN_DETS_PER_CAMERA,
) -> dict:
    """Label-free adaptation to a NEW camera: recompute the ground-cue offset (all modes) and the VP bias from its own detections.
    Returns a copy; cue bias / sigma(Z) and class priors stay the KITTI-train values."""
    Q = dict(
        P,
        bias=dict(P["bias"]),
        modes={m: dict(v, offsets=dict(v["offsets"])) for m, v in P["modes"].items()},
    )
    for m in Q["modes"]:
        Q["modes"][m]["offsets"].update(camera_offsets(det, Q, m, min_dets))
    if P["d3"].get("bias_correct") and frames is not None:
        Q["bias"].update(vp_biases(frames))
        for m in Q["modes"]:  # the offsets depend on the bias: recompute
            Q["modes"][m]["offsets"].update(camera_offsets(det, Q, m, min_dets))
    return Q


# ------------------------------------------------------------------ D5
class TrackDepth:
    """D5: HybridEKF (state [ln box scale, 1/TTC, c], ln Z = c - ln scale) fed with the D4 depth. `step` returns the filtered depth.
    One instance per track; with sigma_d4 NaN it is exactly the box-scale EKF-h (depth = prior-free, c vague -> NaN until a depth is seen)."""

    def __init__(self, ekf_p: dict, kappa: float, floor: float, alpha_dt: float = 0.1):
        self.f = HybridEKF(dict(ekf_p, alpha_dt=alpha_dt))
        self.kappa, self.floor = kappa, floor

    def step(self, t, w, h, z_hint, z_d4, sigma_d4, height_only=True) -> dict:
        lz = math.log(z_d4) if z_d4 and np.isfinite(z_d4) and z_d4 > 0 else None
        o = self.f.step(
            t,
            w,
            h,
            z_hint,
            height_only,
            lz,
            meas_sigma(sigma_d4, self.kappa, self.floor) if lz is not None else None,
        )
        x = self.f.x3
        o["z"] = (
            float(math.exp(x[2] - x[0]))
            if x is not None and self.f.P3[2, 2] < 25.0
            else float("nan")
        )  # c vague -> no depth yet
        return o
