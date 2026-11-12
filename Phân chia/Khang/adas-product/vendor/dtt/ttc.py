# vendored from Distance_TTC_v2@f4c7ada:src/dtt/ttc.py
"""Time-to-collision (TTC) from a track's history + warning levels + metrics.

Conventions: Z = forward distance (m), h = box height (px), dt = 1/fps, all TTC refer to the LAST frame
of the window. A TTC of NaN means "no TTC" (object not closing) and is treated as Safe.
"""
import numpy as np
import pandas as pd

LEVELS = ["Safe", "Warning", "Critical"]          # index 0, 1, 2


def z_from_box(fy, H, h_px):
    """Pinhole model: Z = f_y * H / h."""
    return fy * H / np.asarray(h_px, float)


def rolling_slope(frames, y, window, dt):
    """Least-squares slope of y over the last `window` frames (units of y per second).

    NaN where fewer than `window` consecutive frames are available.
    """
    frames = np.asarray(frames); y = np.asarray(y, float)
    out = np.full(len(y), np.nan)
    t = np.arange(window) * dt
    tc = t - t.mean()
    for i in range(window - 1, len(y)):
        if frames[i] - frames[i - window + 1] != window - 1:      # gap in the track
            continue
        out[i] = np.sum(tc * (y[i - window + 1:i + 1] - y[i - window + 1:i + 1].mean())) / np.sum(tc ** 2)
    return out


def ttc_from_depth(frames, z, ttc_cfg):
    """TTC from a distance series: v_close = -slope(Z); TTC = Z / v_close if v_close > min_closing else NaN.

    Returns (v_close, ttc). Used for GT depth and for dist-diff (Z_hat from box height)."""
    dt = 1.0 / ttc_cfg["fps"]
    v = -rolling_slope(frames, z, ttc_cfg["window"], dt)
    ok = v > ttc_cfg["min_closing_mps"]               # NaN compares False -> no TTC
    ttc = np.where(ok, np.asarray(z, float) / np.where(ok, v, 1.0), np.nan)
    return v, ttc


def ttc_from_scale(frames, h_px, z_hat, ttc_cfg):
    """Scale-change TTC (Dagan et al. 2004). Z ~ 1/h  =>  d ln(h)/dt = s = v/Z  =>  TTC = 1/s.

    H cancels, so no object height is needed. z_hat is only used to check that the implied closing
    speed s*Z exceeds min_closing_mps. The slope of ln(h) over the window is the rate at the window
    MIDDLE, so half a window is subtracted to give the TTC at the last frame (TTC shrinks 1 s per s).
    Returns (s, ttc)."""
    dt = 1.0 / ttc_cfg["fps"]
    s = rolling_slope(frames, np.log(np.asarray(h_px, float)), ttc_cfg["window"], dt)
    ok = s * np.asarray(z_hat, float) > ttc_cfg["min_closing_mps"]
    half_window_s = (ttc_cfg["window"] - 1) * dt / 2
    ttc = np.where(ok, np.maximum(1.0 / np.where(ok, s, 1.0) - half_window_s, 0.0), np.nan)
    return s, ttc


def warning_level(ttc, ttc_cfg):
    """0 Safe, 1 Warning (TTC <= warn_s), 2 Critical (TTC <= critical_s). NaN -> Safe."""
    ttc = np.asarray(ttc, float)
    lvl = np.zeros(ttc.shape, int)
    valid = ~np.isnan(ttc)
    lvl[valid & (ttc <= ttc_cfg["warn_s"])] = 1
    lvl[valid & (ttc <= ttc_cfg["critical_s"])] = 2
    return lvl


# ------------------------------------------------------------------ metrics
def ttc_error_stats(df, pred_col, ttc_cfg):
    """TTC errors on rows with GT TTC in (0, max_ttc_s].

    mae/median/abs_rel use rows where the method also produced a TTC (coverage says how many).
    mae_missing_as_max counts a missing prediction as max_ttc_s ("nothing to fear"), a harsher view."""
    mx = ttc_cfg["max_ttc_s"]
    d = df[(df["ttc_gt"] > 0) & (df["ttc_gt"] <= mx)]
    both = d[d[pred_col].notna()]
    err = (both[pred_col] - both["ttc_gt"]).abs()
    filled = d[pred_col].fillna(mx).clip(upper=mx)
    return {
        "n_gt_ttc_frames": int(len(d)),
        "n_pred_available": int(len(both)),
        "coverage": float(len(both) / len(d)) if len(d) else None,
        "mae_s": float(err.mean()) if len(both) else None,
        "median_abs_err_s": float(err.median()) if len(both) else None,
        "abs_rel_err": float((err / both["ttc_gt"]).mean()) if len(both) else None,
        "mae_missing_as_max_s": float((filled - d["ttc_gt"]).abs().mean()) if len(d) else None,
    }


def confusion(df, pred_level_col):
    """3x3 matrix, rows = GT level, cols = predicted level, plus per-class precision/recall."""
    m = np.zeros((3, 3), int)
    for g, p in zip(df["lvl_gt"], df[pred_level_col]):
        m[int(g), int(p)] += 1
    out = {"labels": LEVELS, "matrix": m.tolist(), "per_class": {}}
    for k, name in enumerate(LEVELS):
        tp, col, row = m[k, k], m[:, k].sum(), m[k, :].sum()
        out["per_class"][name] = {"precision": float(tp / col) if col else None,
                                  "recall": float(tp / row) if row else None, "support": int(row)}
    gt_alert = m[1:, :].sum()
    out["recall_warning_or_critical"] = float(m[1:, 1:].sum() / gt_alert) if gt_alert else None
    return out


def level_counts(df):
    """GT Safe/Warning/Critical frame counts and number of distinct tracks reaching each level."""
    out = {}
    for k, name in enumerate(LEVELS):
        sub = df[df["lvl_gt"] == k]
        out[name] = {"frames": int(len(sub)), "tracks": int(sub.groupby(["seq", "track_id"]).ngroups)}
    return out


def summarize(df, ttc_cfg):
    """All headline metrics for a per-frame table."""
    return {
        "n_frames": int(len(df)),
        "n_tracks": int(df.groupby(["seq", "track_id"]).ngroups),
        "gt_level_counts": level_counts(df),
        "ttc_dist_diff": ttc_error_stats(df, "ttc_dd", ttc_cfg),
        "ttc_scale_change": ttc_error_stats(df, "ttc_sc", ttc_cfg),
        "z_mae_dist_diff_m": float((df["z_hat"] - df["z_gt"]).abs().mean()) if len(df) else None,
        "confusion_dist_diff": confusion(df, "lvl_dd"),
        "confusion_scale_change": confusion(df, "lvl_sc"),
    }
