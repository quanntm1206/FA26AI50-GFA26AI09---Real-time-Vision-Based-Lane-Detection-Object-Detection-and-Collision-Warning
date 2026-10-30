"""KITTI Tracking side of the v4 audit: per-frame tables for any distance method, both references, repeatability and TTC scores.

Re-uses scripts/04_run_ttc.py (gt_table / yolo_table, loaded through audit.load_script) and dtt.ttc. YOLO tracks come from the
disk cache only: ultralytics is blocked, so a missing cache file raises instead of silently re-running the detector."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import tracking_io as tio
from . import ttc as T
from .audit import REF_COL, REFS, ref_height, for_ref
from .geometry import apply_height_offset, fit_height_offset
from .metrics import repeatability
from .reference import z_nearest

sys.modules["ultralytics"] = None          # `import ultralytics` now raises ImportError -> tio.yolo_tracks cannot re-run YOLO


TRACK_REF_COL = {"near": "z_near", "center": "z_center"}     # reference distance columns of the tables made here


def label_refs(cfg: dict, seq: str) -> pd.DataFrame:
    """Per (track, frame) label row: centre Z, nearest-corner z_near, and closing speed + GT TTC for each reference."""
    lab = tio.read_labels(cfg, seq)
    lab = lab[lab.type.isin(cfg["filter"]["classes"])].copy()
    lab["z_near"] = z_nearest(lab.Z, lab.l, lab.w, lab.ry)
    lab["z_center"] = lab.Z                                 # the 04 tables already have a column Z (gt mode), so keep our own name
    parts = []
    for _, g in lab.sort_values(["track_id", "frame"]).groupby("track_id"):
        g = g.copy()
        for ref, col in {"near": "z_near", "center": "Z"}.items():
            g["v_" + ref], g["ttc_" + ref] = T.ttc_from_depth(g.frame.to_numpy(), g[col].to_numpy(), cfg["ttc"])
        parts.append(g)
    return pd.concat(parts)[["track_id", "frame", "z_center", "z_near", "v_near", "ttc_near", "v_center", "ttc_center"]]


def method_tables(cfg: dict, mod04, z_fn, cache_dir, seqs=None) -> dict:
    """{'gt': df, 'yolo': df} for one distance method. z_fn(fy, cls, h_px) -> Z_hat replaces the prior-height lookup of 04.
    Each df = the table of 04 (rows with a full TTC window, filter passed at frame t) + the columns of label_refs()."""
    def predict_series(g, fy, priors, tcfg):               # same as 04's, but the distance comes from z_fn
        g["z_hat"] = z_fn(fy, g["cls"], g["h_px"])
        g["v_hat"], g["ttc_dd"] = T.ttc_from_depth(g["frame"].to_numpy(), g["z_hat"].to_numpy(), tcfg)
        _, g["ttc_sc"] = T.ttc_from_scale(g["frame"].to_numpy(), g["h_px"].to_numpy(), g["z_hat"].to_numpy(), tcfg)
        return g

    original, out = mod04.predict_series, {"gt": [], "yolo": []}
    mod04.predict_series = predict_series
    try:
        for seq in seqs or tio.list_sequences(cfg):
            refs = label_refs(cfg, seq)
            gt = mod04.gt_table(cfg, seq, None)
            yo = mod04.yolo_table(cfg, seq, None, gt, cache_dir)
            for mode, df in (("gt", gt), ("yolo", yo)):
                df = df.copy()
                df["seq"] = seq
                out[mode].append(df.merge(refs, on=["track_id", "frame"], how="left", validate="m:1"))
    finally:
        mod04.predict_series = original
    result = {m: pd.concat(p, ignore_index=True) for m, p in out.items()}
    for df in result.values():
        df["near_ok"] = df.z_near >= cfg["filter"]["min_z_m"]
        assert np.allclose(df.ttc_center.fillna(-1), df.ttc_gt.fillna(-1)), "centre GT TTC differs from 04's ttc_gt"
    return result


def tracking_repeatability(df, ref: str, cfg: dict) -> dict:
    """repeatability() of e = log(Z_hat / Z_ref) per observation; track key = seq + GT track id, t = frame."""
    d = df[df.near_ok] if ref == "near" else df
    e = np.log(d.z_hat.to_numpy() / d[TRACK_REF_COL[ref]].to_numpy())
    return repeatability(e, d.seq.astype(str) + "_" + d.track_id.astype(str), d.frame, cfg["v4"]["repeatability"]["rc_factor"])


def ttc_scores(df, ref: str, pred_col: str, cfg: dict, both_refs: bool = False) -> dict:
    """TTC score against the GT TTC of one reference, on rows with GT TTC in (0, max_ttc_s].
    mae / median / signed mean error (pred - gt, seconds) use rows where the method gave a TTC; recall = share of GT
    Warning+Critical frames the method also flags. both_refs=True restricts to rows valid for BOTH references, so the
    centre and the near scores are computed on the same frames."""
    tc = cfg["ttc"]
    mx, gt_col = tc["max_ttc_s"], "ttc_" + ref
    ok = df[gt_col].between(0, mx, inclusive="right")
    if ref == "near" or both_refs:
        ok &= df.near_ok
    if both_refs:
        ok &= df.ttc_center.between(0, mx, inclusive="right") & df.ttc_near.between(0, mx, inclusive="right")
    d = df[ok]
    got = d[d[pred_col].notna()]
    err = got[pred_col] - got[gt_col]
    lvl_gt, lvl_pred = T.warning_level(d[gt_col], tc), T.warning_level(d[pred_col], tc)
    alert = lvl_gt >= 1
    return dict(n_gt_ttc_frames=int(len(d)), n_pred=int(len(got)),
                mae_s=float(err.abs().mean()), median_abs_err_s=float(err.abs().median()), signed_mean_err_s=float(err.mean()),
                n_alert_frames=int(alert.sum()),
                recall_warning_or_critical=float((lvl_pred[alert] >= 1).mean()) if alert.any() else None)


def implied_offset_s(df, cfg: dict) -> dict:
    """mean (Z_center - Z_near) / v_closing in seconds on rows with a centre GT TTC in (0, max]: the TTC a centre-based
    method over-states against the near reference."""
    mx = cfg["ttc"]["max_ttc_s"]
    d = df[df.ttc_center.between(0, mx, inclusive="right") & df.near_ok]
    off = (d.z_center - d.z_near) / d.v_center
    return dict(n=int(len(d)), mean_s=float(off.mean()), median_s=float(off.median()), mean_gap_m=float((d.z_center - d.z_near).mean()))


def tracking_methods(cfg, fit, prior_file):
    """Distance methods scored on Tracking: {name: z_fn}, {ref: {label: name}}, and their fitted parameters.
    V2-asis = H_eff of the baseline run (centre-fitted); V2-M = H fitted against the reference being scored; G = class height + offset."""
    classes = cfg["filter"]["classes"]
    H_asis = json.loads(Path(prior_file).read_text())["priors"]
    H = {r: ref_height(for_ref(fit, r), r, classes) for r in REFS}
    G = {r: fit_height_offset(for_ref(fit, r), REF_COL[r], classes) for r in REFS}
    height_fn = lambda Hd: (
        lambda fy, cls, h: fy * cls.map(Hd).to_numpy(float) / np.asarray(h, float)
    )
    gfn = lambda P: lambda fy, cls, h: apply_height_offset(fy, P, cls, h)
    fns = {
        "V2-asis": height_fn(H_asis),
        "V2-M-near": height_fn(H["near"]),
        "V2-M-center": height_fn(H["center"]),
        "G-near": gfn(G["near"]),
        "G-center": gfn(G["center"]),
    }
    scored = {
        "near": {"V2-asis": "V2-asis", "V2-M": "V2-M-near", "G": "G-near"},
        "center": {"V2-asis": "V2-asis", "V2-M": "V2-M-center", "G": "G-center"},
    }
    return fns, scored, dict(H_asis=H_asis, H_M=H, G=G)
def seq_calib(cfg: dict, seq: str) -> dict:
    """fx, fy, cx, cy from P2 of a Tracking sequence and the image size (PNG header of its first frame)."""
    from .kitti_io import image_size

    line = next(
        l
        for l in (tio.tracking_dir(cfg) / "calib" / f"{seq}.txt")
        .read_text()
        .splitlines()
        if l.startswith("P2:")
    )
    p = [float(x) for x in line.split()[1:]]
    first = sorted((tio.tracking_dir(cfg) / "image_02" / seq).glob("*.png"))[0]
    w, h = image_size(first)
    return dict(fx=p[0], cx=p[2], fy=p[5], cy=p[6], img_w=float(w), img_h=float(h))


def method_tables_calib(cfg: dict, mod04, z_fn, cache_dir, seqs) -> dict:
    """Like method_tables, but z_fn(calib, g) -> Z_hat sees the sequence calibration and the whole box table g
    (x1,y1,x2,y2, cls, h_px, frame), so methods that use box width / position (CAND) can be scored."""
    holder = {}

    def predict_series(g, fy, priors, tcfg):
        g["z_hat"] = z_fn(holder["calib"], g)
        g["v_hat"], g["ttc_dd"] = T.ttc_from_depth(
            g["frame"].to_numpy(), g["z_hat"].to_numpy(), tcfg
        )
        _, g["ttc_sc"] = T.ttc_from_scale(
            g["frame"].to_numpy(), g["h_px"].to_numpy(), g["z_hat"].to_numpy(), tcfg
        )
        return g

    original, out = mod04.predict_series, {"gt": [], "yolo": []}
    mod04.predict_series = predict_series
    try:
        for seq in seqs:
            holder["calib"] = seq_calib(cfg, seq)
            refs = label_refs(cfg, seq)
            gt = mod04.gt_table(cfg, seq, None)
            yo = mod04.yolo_table(cfg, seq, None, gt, cache_dir)
            for mode, df in (("gt", gt), ("yolo", yo)):
                df = df.copy()
                df["seq"] = seq
                out[mode].append(
                    df.merge(refs, on=["track_id", "frame"], how="left", validate="m:1")
                )
    finally:
        mod04.predict_series = original
    result = {m: pd.concat(p, ignore_index=True) for m, p in out.items()}
    for df in result.values():
        df["near_ok"] = df.z_near >= cfg["filter"]["min_z_m"]
        assert np.allclose(df.ttc_center.fillna(-1), df.ttc_gt.fillna(-1)), (
            "centre GT TTC differs from 04's ttc_gt"
        )
    return result
