"""v6 shared code: object / detection tables, the cues and the candidate methods.

Scripts 50-56 all go through these functions, so the locked Test run uses exactly the code that was selected on Val.
Cues of one object (reference = nearest face):
  V2-M  f_y * H[class] / h                                  (baseline, unchanged)
  GP    f_y * cam_h / (y2 - c_y)                            (ground contact; NaN if the box bottom touches the image bottom)
  FM    percentile of the depth model inside a ROI of the box
  SS    s * FM, s = median(V2-M / FM) over the OTHER detections of the frame (scale of the depth model set by many objects)
  GPc / FMc  GP / FM divided by the camera's own median ratio to V2-M over ALL its detections (self-calibration without
        labels: removes a horizon / camera-height / depth-scale offset of a camera; added after the first Val run showed
        +19 % (GP) and +17 % (FM) day offsets on D2/D4)
Candidates: single cues (bias-corrected, V2-M where the cue is missing) and inverse-variance fusions with V2-M."""

import numpy as np
import pandas as pd

from .audit import add_cx, load_script
from .config import latest_run, path_of
from .fusion import corrected, fit_cue, frame_scale_loo, fuse_log
from .geometry import ground_plane_z
from .kitti_io import apply_filter, image_size, load_all_objects, read_calib
from .matching import greedy_match
from .reference import z_nearest
from .split import load_split

CANDIDATES = ["GP", "FU", "GPc", "FUc", "FM", "FMc", "SS", "FF", "FFc", "F3", "F3c", "GS"]
FUSIONS = {
    "FU": ["v2m", "gp"],
    "FUc": ["v2m", "gpc"],
    "FF": ["v2m", "fm"],
    "FFc": ["v2m", "fmc"],
    "F3": ["v2m", "gp", "fm"],
    "F3c": ["v2m", "gpc", "fmc"],
    "GS": ["v2m", "gp", "ss"],
}
SINGLE = {"GP": "gp", "GPc": "gpc", "FM": "fm", "FMc": "fmc", "SS": "ss"}
FITTED_CUES = ("gp", "gpc", "fm", "fmc", "ss")


# ------------------------------------------------------------------ tables
def test_objects(cfg: dict):
    """Filtered objects of the TEST split only (day D3) + all test frame names. Only the locked Test script calls this."""
    split = load_split(latest_run(cfg, "split") / "split.json")
    df = load_all_objects(cfg)
    for k in ("split", "holdout", "day"):
        df[k] = df.frame.map(lambda f: split[f][k])
    frames = sorted(f for f, v in split.items() if v["split"] == "test")
    kept = apply_filter(df[df.split == "test"], cfg)
    kept["z_near"] = z_nearest(kept.Z, kept.dim_l, kept.dim_w, kept.ry)
    kept["near_ok"] = kept.z_near >= cfg["filter"]["min_z_m"]
    add_cx(kept, cfg)
    return kept.reset_index(drop=True), frames


def detections(cfg: dict, frames) -> pd.DataFrame:
    """All cached YOLO detections (KITTI-mapped classes) of `frames`, with the frame's intrinsics and image height."""
    mod03 = load_script("03_run_distance.py")
    dets = mod03.load_detections(cfg)
    base = path_of(cfg, "kitti_object")
    rows = []
    for f in frames:
        boxes, cls, conf = dets.get(f, (np.zeros((0, 4)), [], np.zeros(0)))
        if not len(boxes):
            continue
        cal = read_calib(base / "calib" / f"{f}.txt")
        _, img_h = image_size(base / "image_2" / f"{f}.png")
        for i, (b, c, s) in enumerate(zip(boxes, cls, conf)):
            rows.append(
                dict(
                    frame=f,
                    det_idx=i,
                    x1=b[0],
                    y1=b[1],
                    x2=b[2],
                    y2=b[3],
                    cls=c,
                    conf=float(s),
                    fy=cal["fy"],
                    cy=cal["cy"],
                    cx=cal["cx"],
                    img_h=img_h,
                )
            )
    return pd.DataFrame(rows)


def match_dets(objs: pd.DataFrame, det: pd.DataFrame, iou_min: float) -> pd.DataFrame:
    """Same one-to-one greedy matching as scripts/03_run_distance.py match_objects, but keeps the detection index."""
    ev = objs.reset_index(drop=True).copy()
    ev["det_idx"], ev["yiou"] = -1, 0.0
    by = {f: g for f, g in det.groupby("frame")}
    for f, rows in ev.groupby("frame").groups.items():
        g = by.get(f)
        if g is None:
            continue
        d_of, iou = greedy_match(
            ev.loc[rows, ["x1", "y1", "x2", "y2"]].to_numpy(),
            g[["x1", "y1", "x2", "y2"]].to_numpy(),
            iou_min,
        )
        ev.loc[rows, "det_idx"] = [
            int(g.det_idx.iloc[j]) if j >= 0 else -1 for j in d_of
        ]
        ev.loc[rows, "yiou"] = iou
    ev["matched"] = ev.det_idx >= 0
    d = det.set_index(["frame", "det_idx"])
    m = ev.matched.to_numpy()
    keys = list(zip(ev.frame[m], ev.det_idx[m]))
    for c in ["x1", "y1", "x2", "y2"]:
        ev["y" + c] = np.nan
        ev.loc[m, "y" + c] = d.loc[keys, c].to_numpy()
    ev["ycls"] = ev.type
    ev.loc[m, "ycls"] = d.loc[keys, "cls"].to_numpy()
    return ev


def box_rows(
    objs: pd.DataFrame, boxes: str, fm_gt: pd.DataFrame, fm_det: pd.DataFrame, fm_cols
) -> pd.DataFrame:
    """One row per object with the box used for prediction ('yolo' = matched detection + detector class, 'gt' = label box +
    GT class) and the depth-model statistics of that same box. Objects need det_idx (match_dets)."""
    if boxes == "yolo":
        b = pd.DataFrame(
            {c: objs["y" + c].to_numpy(float) for c in ["x1", "y1", "x2", "y2"]}
        )
        b["cls"] = objs.ycls.to_numpy()
        fm = (
            fm_det.set_index(["frame", "det_idx"])
            .loc[list(zip(objs.frame, objs.det_idx)), fm_cols]
            .to_numpy()
        )
    else:
        b = pd.DataFrame({c: objs[c].to_numpy(float) for c in ["x1", "y1", "x2", "y2"]})
        b["cls"] = objs.type.to_numpy()
        fm = (
            fm_gt.set_index(["frame", "idx"])
            .loc[list(zip(objs.frame, objs.idx)), fm_cols]
            .to_numpy()
        )
    for c in ["frame", "det_idx", "fy", "cy", "img_h"]:
        b[c] = objs[c].to_numpy()
    b[list(fm_cols)] = fm
    return b


# ------------------------------------------------------------------ cues and methods
def v2m_z(b, H):
    return (
        b.fy.to_numpy(float)
        * np.array([H[c] for c in b.cls])
        / (b.y2 - b.y1).to_numpy(float)
    )


def gp_z(b, cfg):
    z = ground_plane_z(
        b.fy,
        b.cy,
        b.y2,
        cfg["camera_height_m"],
        cfg["horizon_offset_px"],
        cfg["gp_min_px"],
    )
    return np.where(
        b.y2.to_numpy(float)
        >= b.img_h.to_numpy(float) - cfg["v6"]["gp_bottom_edge_px"],
        np.nan,
        z,
    )


def det_ratio(det_b, H, fm_col, cfg):
    """Z_V2M / Z_FM of each detection usable for the frame scale (box tall enough, finite FM); NaN otherwise."""
    h = (det_b.y2 - det_b.y1).to_numpy(float)
    fm = det_b[fm_col].to_numpy(float)
    ok = (h >= cfg["v6"]["min_det_box_h_px"]) & np.isfinite(fm) & (fm > 0)
    return np.where(ok, v2m_z(det_b, H) / np.where(ok, fm, 1.0), np.nan)


def camera_key(fy, cy):
    """One camera = one calibration (KITTI: one recording day)."""
    return np.char.add(np.char.add(np.round(np.asarray(fy, float), 3).astype(str), "_"), np.round(np.asarray(cy, float), 3).astype(str))


def camera_offsets(det_b, H, fm_col, cfg) -> dict:
    """camera -> median log(cue / V2-M) of GP and FM over all its usable detections (no ground truth used)."""
    h = (det_b.y2 - det_b.y1).to_numpy(float)
    v2 = v2m_z(det_b, H)
    use = h >= cfg["v6"]["min_det_box_h_px"]
    e = dict(gp=np.log(gp_z(det_b, cfg) / v2), fm=np.log(det_b[fm_col].to_numpy(float) / v2))
    key = camera_key(det_b.fy, det_b.cy)
    out = {}
    for k in np.unique(key):
        m = (key == k) & use
        out[str(k)] = {c: dict(offset=float(np.nanmedian(v[m])), n=int(np.isfinite(v[m]).sum())) for c, v in e.items()}
    return out


def cues(b, det_b, Q, cfg) -> dict:
    """Raw cue distances of the rows of b. det_b = detection rows (with fm columns) of the same frames."""
    fm = b[Q["fm_col"]].to_numpy(float)
    s = frame_scale_loo(
        b.frame,
        b.det_idx,
        det_b.frame,
        det_b.det_idx,
        det_ratio(det_b, Q["H"], Q["fm_col"], cfg),
        Q["ss_min"],
    )
    off = camera_offsets(det_b, Q["H"], Q["fm_col"], cfg)
    key = camera_key(b.fy, b.cy)
    gp = gp_z(b, cfg)
    fm = np.where(fm > 0, fm, np.nan)
    none = {"gp": {"offset": 0.0}, "fm": {"offset": 0.0}}  # camera without detections: no correction
    corr = {c: np.exp(-np.array([off.get(str(k), none)[c]["offset"] for k in key])) for c in ("gp", "fm")}
    return dict(v2m=v2m_z(b, Q["H"]), gp=gp, fm=fm, ss=s * fm, gpc=gp * corr["gp"], fmc=fm * corr["fm"])


def methods(c: dict, P: dict) -> dict:
    """All methods from the cues and the fitted cue parameters P[cue] (fit_cue dicts)."""
    out = {"V2-M": c["v2m"]}
    for name, cue in SINGLE.items():
        z = corrected(c[cue], P[cue])
        out[name] = np.where(np.isfinite(z), z, c["v2m"])
    for name, parts in FUSIONS.items():
        out[name] = fuse_log([c[k] for k in parts], [P[k] for k in parts])
    return out


def fit_cues(c: dict, z_ref, cfg) -> dict:
    v6 = cfg["v6"]
    P = {
        k: fit_cue(c[k], z_ref, v6["sigma_z_bins_m"], v6["sigma_min"])
        for k in FITTED_CUES
    }
    P["v2m"] = fit_cue(
        c["v2m"], z_ref, v6["sigma_z_bins_m"], v6["sigma_min"], fix_bias=0.0
    )
    return P


# ------------------------------------------------------------------ one object, plain floats (latency / app port)
def fuc_one(fy, cy, y2, box_h, H, gp_offset, cam_h, horizon, gp_min, P):
    """FUc for ONE object with plain floats (what an app runs per object; the camera GP offset is a running value)."""
    z_v = fy * H / box_h
    dy = y2 - (cy + horizon)
    num, den = 0.0, 0.0
    for z, p in ((z_v, P["v2m"]), ((fy * cam_h / dy) * np.exp(-gp_offset) if dy > gp_min else None, P["gpc"])):
        if z is None:
            continue
        zc = z * np.exp(-p["bias"])
        w = 1.0 / max(p["a"] + p["b"] * zc, p["sigma_min"]) ** 2
        num += w * np.log(zc)
        den += w
    return float(np.exp(num / den))
