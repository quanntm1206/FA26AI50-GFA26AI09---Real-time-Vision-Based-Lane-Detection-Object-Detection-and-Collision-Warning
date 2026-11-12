# vendored from Distance_TTC_v2@f4c7ada:src/dtt/geometry.py
"""Pinhole distance from box height, and the class height priors."""

import numpy as np
import pandas as pd


def z_from_height(f_y, H, h_px):
    """Similar triangles: z = f_y * H / h_px  (f_y, h_px in pixels; H in metres -> z in metres). Vectorised."""
    return np.asarray(f_y, float) * np.asarray(H, float) / np.asarray(h_px, float)


def fixed_priors(cfg: dict) -> dict:
    """B1: textbook heights from config (not fitted)."""
    return dict(cfg["prior_fixed_h"])


def learned_priors(train_objects: pd.DataFrame, classes) -> dict:
    """V1: median label height (dim_h) per class, computed on TRAIN objects only."""
    sub = train_objects[train_objects.type.isin(classes)]
    return sub.groupby("type").dim_h.median().to_dict()


def lookup(priors: dict, classes) -> np.ndarray:
    """Prior height for each entry of `classes`."""
    return np.array([priors[c] for c in classes], float)


# ---------- V2: effective-height prior ----------
def fit_effective_height(train_objects: pd.DataFrame, classes) -> dict:
    """H_eff[class] = median of gt_z * box_h / f_y over TRAIN objects.
    The 2D box of a 3D object is taller than f*H/Z (its near bottom edge projects lower), so this is larger than dim_h."""
    sub = train_objects[train_objects.type.isin(classes)]
    h_eff = sub.Z * sub.box_h / sub.fy
    return h_eff.groupby(sub.type).median().to_dict()


# ---------- V3: ground-plane cue and fusion ----------
# LEGACY: fuse / fit_fusion_weight are the rejected V3 (one fixed weight, centre reference, report §3.4).
# The final method FUc uses ground_plane_z + dtt.v6.gp_z (adds the image-bottom rule) + dtt.fusion.fuse_log.
def ground_plane_z(f_y, c_y, y_bottom, cam_h, offset_px=0.0, min_px=5.0):
    """Object standing on a flat road: Z = f_y * cam_h / (y_bottom - horizon_row). NaN where y_bottom - horizon <= min_px."""
    dy = np.asarray(y_bottom, float) - (np.asarray(c_y, float) + offset_px)
    safe = np.where(dy > min_px, dy, 1.0)
    return np.where(dy > min_px, np.asarray(f_y, float) * cam_h / safe, np.nan)


def fuse(z_v2, z_gp, w):
    """Geometric blend exp(w*log z_v2 + (1-w)*log z_gp); falls back to z_v2 where z_gp is NaN (invalid)."""
    z_v2, z_gp = np.asarray(z_v2, float), np.asarray(z_gp, float)
    ok = np.isfinite(z_gp)
    blend = np.exp(w * np.log(z_v2) + (1 - w) * np.log(np.where(ok, z_gp, 1.0)))
    return np.where(ok, blend, z_v2)


def fit_fusion_weight(z_v2, z_gp, gt, step=0.05):
    """One scalar w in [0,1] (grid, `step`) minimising AbsRel of fuse() on TRAIN. Returns (w, {w: abs_rel})."""
    gt = np.asarray(gt, float)
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, step), 10)
    curve = {float(w): float(np.mean(np.abs(fuse(z_v2, z_gp, w) - gt) / gt)) for w in grid}
    return min(curve, key=lambda w: (curve[w], w)), curve


# ---------- G: class height + class offset ----------
def fit_height_offset(train_objects: pd.DataFrame, z_ref_col: str, classes) -> dict:
    """Method G, per class: H = median label height dim_h, d = median(Z_ref - f_y*H/box_h).
    d is the constant offset that moves 'distance to the height-plane' to the chosen reference (centre or nearest corner).
    Returns {class: (H, d)}."""
    sub = train_objects[train_objects.type.isin(classes)]
    out = {}
    for c, g in sub.groupby("type"):
        H = float(g.dim_h.median())
        out[c] = (H, float((g[z_ref_col] - g.fy * H / g.box_h).median()))
    return out


def apply_height_offset(fy, params: dict, classes, h_px):
    """G: Z = f_y * H[class] / h_px + d[class]. Vectorised; `classes` has one entry per box."""
    H = lookup({c: v[0] for c, v in params.items()}, classes)
    d = lookup({c: v[1] for c, v in params.items()}, classes)
    return z_from_height(fy, H, h_px) + d
