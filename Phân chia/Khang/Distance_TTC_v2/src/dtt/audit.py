"""Shared helpers of the v4 audit scripts (10_audit_repeatability.py, 11_audit_accuracy.py).

Rule: the Test day (split == 'test', day D3) is dropped right after the labels are loaded and never used again."""
import importlib.util
import sys

import numpy as np
import pandas as pd

from .config import PROJECT_DIR, latest_run
from .kitti_io import apply_filter, load_all_objects
from .metrics import bin_labels, bin_names, bootstrap_mean, by_group, per_object_value
from .reference import z_nearest
from .split import dup_components, load_split

REFS = ["near", "center"]
REF_COL = {"near": "z_near", "center": "Z"}        # column of the kept-objects table that holds each reference distance


def load_script(filename: str):
    """Import scripts/<filename> as a module (their names start with a digit, so a plain import is impossible)."""
    path = PROJECT_DIR / "scripts" / filename
    spec = importlib.util.spec_from_file_location("script_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_audit_objects(cfg: dict):
    """Filtered Object-benchmark objects WITHOUT the Test day.
    Returns (kept, frames, info): kept has split/holdout/day, z_near and near_ok (z_near >= filter.min_z_m);
    frames = sorted non-test frame names; info = what was dropped (for the JSON)."""
    split = load_split(latest_run(cfg, "split") / "split.json")
    df = load_all_objects(cfg)
    for k in ("split", "holdout", "day"):
        df[k] = df.frame.map(lambda f: split[f][k])
    banned_day = cfg["v4"]["fit_splits_exclude_day"]
    is_test = (df.split == "test") | (df.day == banned_day)
    info = dict(test_label_rows_dropped=int(is_test.sum()), test_frames_dropped=int(df.frame[is_test].nunique()),
                banned_day=banned_day)
    df = df[~is_test].copy()
    assert not (df.split == "test").any() and not (df.day == banned_day).any(), "Test day rows survived the drop"
    kept = apply_filter(df, cfg)
    kept["z_near"] = z_nearest(kept.Z, kept.dim_l, kept.dim_w, kept.ry)
    kept["near_ok"] = kept.z_near >= cfg["filter"]["min_z_m"]
    info.update(label_rows_used=len(df), kept_objects=len(kept), near_excluded_z_near_below_min_z=int((~kept.near_ok).sum()),
                near_excluded_by_split={s: int(((kept.split == s) & ~kept.near_ok).sum()) for s in sorted(kept.split.unique())},
                splits_present=sorted(kept.split.unique()), days_present=sorted(kept.day.unique()))
    return kept.reset_index(drop=True), sorted(df.frame.unique()), info


def fit_set(kept):
    """What every fitted quantity uses: filtered objects of train frames minus the holdout frames."""
    return kept[(kept.split == "train") & ~kept.holdout]


def for_ref(df, ref: str):
    """Objects usable for a reference: near drops objects whose nearest corner is closer than filter.min_z_m."""
    return df[df.near_ok] if ref == "near" else df


def frame_clusters(cfg: dict, frames) -> dict:
    """frame -> dHash near-duplicate cluster id, computed on the given (non-test) frames only."""
    split = load_split(latest_run(cfg, "split") / "split.json")
    all_frames = sorted(split)                                  # same order as list_frames when the hashes were made
    hashes = np.load(latest_run(cfg, "split") / "dhash.npy")
    assert len(hashes) == len(all_frames)
    row = {f: i for i, f in enumerate(all_frames)}
    sel = np.array([row[f] for f in frames])
    comp = dup_components(hashes[sel], cfg["dup_check"]["hamming_max"])
    return dict(zip(frames, comp.tolist()))


def ref_height(df, ref: str, classes) -> dict:
    """H[class] = median(Z_ref * box_h / f_y): the 'effective height' for a reference. ref='center' is exactly fit_effective_height."""
    sub = df[df.type.isin(classes)]
    return (sub[REF_COL[ref]] * sub.box_h / sub.fy).groupby(sub.type).median().to_dict()


def val_with_yolo(cfg: dict, mod03, kept, frames):
    """Filtered Val objects + the YOLO box/class matched to each (same matching as scripts/03_run_distance.py).
    Columns added: matched, yiou, yx1..yy2, ybox_h, ybox_w, ycls (detector class or GT class if unmatched)."""
    ev = kept[kept.split == "val"].reset_index(drop=True)
    keep = set(frames)
    dets = {f: v for f, v in mod03.load_detections(cfg).items() if f in keep}      # no Test frame is ever matched
    matched, iou, box, cls = mod03.match_objects(ev, dets, cfg["yolo"]["match_iou"])
    ev["matched"], ev["yiou"] = matched, iou
    for i, c in enumerate(["yx1", "yy1", "yx2", "yy2"]):
        ev[c] = box[:, i]
    ev["ybox_h"], ev["ybox_w"] = ev.yy2 - ev.yy1, ev.yx2 - ev.yx1
    ev["ycls"] = np.where(matched, cls, ev.type.to_numpy())
    return ev


def class_height(H: dict, classes) -> np.ndarray:
    return np.array([H[c] for c in classes], float)


def jitter_sensitivity(predict, h_px, w_px, z_ref, edges, jitters) -> dict:
    """How much does a distance method move when the box is a few pixels off?
    predict(h_px, w_px) -> Z (any method: V2-M, G, the SVR candidate ...). For each j in `jitters` the box height AND width
    are shifted by +j and by -j px; result[j][bin] = mean |Z' - Z| / Z over the objects of that distance bin (z_ref decides
    the bin), averaged over the two signs. 'all' = every object."""
    h, w, z_ref = np.asarray(h_px, float), np.asarray(w_px, float), np.asarray(z_ref, float)
    base = predict(h, w)
    bins = bin_labels(z_ref, edges)
    out = {}
    for j in jitters:
        dev = np.mean([np.abs(predict(h + s * j, w + s * j) - base) / base for s in (1, -1)], axis=0)
        out[str(j)] = {"all": float(dev.mean())} | {b: float(dev[bins == b].mean()) for b in bin_names(edges) if (bins == b).any()}
    return out


def metric_cis(pred, gt, frames, cfg: dict) -> dict:
    """AbsRel, MAE, signed bias, delta10 with a 95 % frame-bootstrap interval each (est, lo, hi), plus n."""
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    out = {m: bootstrap_mean(per_object_value(pred, gt, m), frames, cfg["bootstrap"]["n"], cfg["seed"], m)
           for m in ["abs_rel", "mae", "bias", "delta10"]}
    out["n"] = int(len(gt))
    return out


def subgroups(pred, gt, groups) -> dict:
    """n, AbsRel and signed bias per distinct value of `groups`."""
    return {g: {k: m[k] for k in ("n", "abs_rel", "bias")} for g, m in by_group(pred, gt, groups).items()}


# ---------- helpers for the model-selection step (12_select_on_val.py, 12b_disnet_reference.py) ----------
def assert_no_test_day(df, cfg: dict) -> None:
    """Raise if any row belongs to the Test split or to the banned day (config v4.fit_splits_exclude_day)."""
    banned = cfg["v4"]["fit_splits_exclude_day"]
    if (df["split"] == "test").any() or (df["day"] == banned).any():
        raise AssertionError(f"Test-day rows present (split == 'test' or day == {banned})")


def add_cx(df, cfg: dict):
    """Add the principal point column cx (kitti_io keeps only fx, fy, cy). Own loader: kitti_io is not changed."""
    from .config import path_of
    from .kitti_io import read_calib
    base = path_of(cfg, "kitti_object") / "calib"
    cx = {f: read_calib(base / f"{f}.txt")["cx"] for f in df.frame.unique()}
    df["cx"] = df.frame.map(cx)
    return df


def assert_no_dup_leak(cfg: dict, kept) -> int:
    """Number of dHash near-duplicate pairs with one frame in the train-fit set and the other in the holdout (must be 0).
    Uses dhash.npy of the current split run, restricted to non-test train frames."""
    from .split import hamming_pairs
    split = load_split(latest_run(cfg, "split") / "split.json")
    all_frames = sorted(split)
    hashes = np.load(latest_run(cfg, "split") / "dhash.npy")
    train = [f for f in all_frames if split[f]["split"] == "train"]
    sel = hashes[np.isin(all_frames, train)]                    # same (sorted) order as `train`
    pairs = hamming_pairs(sel, cfg["dup_check"]["hamming_max"])
    hold = {f: split[f]["holdout"] for f in train}
    n = sum(hold[train[i]] != hold[train[j]] for i, j, _ in pairs)
    assert n == 0, f"{n} near-duplicate pairs between train-fit and holdout"
    return int(n)


def match_yolo(cfg: dict, mod03, objs, frames):
    """Same as val_with_yolo but for any set of filtered objects (all objects of each of its frames must be present)."""
    ev = objs.reset_index(drop=True).copy()
    keep = set(frames)
    dets = {f: v for f, v in mod03.load_detections(cfg).items() if f in keep}
    matched, iou, box, cls = mod03.match_objects(ev, dets, cfg["yolo"]["match_iou"])
    ev["matched"], ev["yiou"] = matched, iou
    for i, c in enumerate(["yx1", "yy1", "yx2", "yy2"]):
        ev[c] = box[:, i]
    ev["ybox_h"], ev["ybox_w"] = ev.yy2 - ev.yy1, ev.yx2 - ev.yx1
    ev["ycls"] = np.where(matched, cls, ev.type.to_numpy())
    return ev
