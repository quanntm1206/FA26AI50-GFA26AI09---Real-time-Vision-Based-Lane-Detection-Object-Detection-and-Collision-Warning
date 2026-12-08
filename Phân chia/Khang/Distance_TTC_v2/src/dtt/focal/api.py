"""Entry points. Inputs are images (numpy arrays) only; nothing here reads a file or a calibration.

estimate_single(gray, fc)            one image: 3 vanishing points -> exact IAC solve (or refusal)
estimate_pooled(gray_iter, fc)       many images of ONE camera: robust angular fit over all orthogonal VP pairs
estimate_video(gray_iter, fc)        frames of ONE camera in time order: two-view self-calibration
ba_window_obs / ba_window / ba_combine   self-calibrating bundle adjustment over windows of a video
fc = cfg["v5_focal"]
"""

import numpy as np

from . import ba, iac, lines, twoview, vp


def image_pairs(gray, fc, rng):
    segs = lines.detect_segments(gray, fc["lines"]["min_len_frac"])
    vps = vp.find_vps(segs, rng, **fc["vp"])
    h, w = gray.shape[:2]
    return vp.orthogonal_pairs(vps, w, h), vps


def estimate_single(gray, fc, rng=None) -> iac.IACResult:
    rng = rng or np.random.default_rng(fc["seed"])
    (pi, pj, kinds), _ = image_pairs(gray, fc, rng)
    h, w = gray.shape[:2]
    if len(pi) < 3:
        return iac.IACResult("too_few", n_eq=len(pi))
    r = iac.solve(
        np.array(pi),
        np.array(pj),
        w,
        h,
        min_sv_ratio=fc["single"]["min_sv_ratio"],
        irls_iter=1,
    )
    f_lo = 0.5 * w / np.tan(np.deg2rad(fc["fov_max_deg"]) / 2)
    f_hi = 0.5 * w / np.tan(np.deg2rad(fc["fov_min_deg"]) / 2)
    if r.status == "ok" and not (
        f_lo <= r.f <= f_hi and 0 <= r.cx <= w and 0 <= r.cy <= h
    ):
        return iac.IACResult("no_solution", n_eq=r.n_eq, sv_ratio=r.sv_ratio)
    return r


def collect_pairs(gray_iter, fc, rng=None):
    """All orthogonal VP pairs of many images (same camera). Returns arrays + kinds + image size."""
    rng = rng or np.random.default_rng(fc["seed"])
    PI, PJ, KIND, size = [], [], [], None
    for g in gray_iter:
        (pi, pj, kinds), _ = image_pairs(g, fc, rng)
        h, w = g.shape[:2]
        if size is None:
            size = (w, h)
        elif size != (w, h):
            raise ValueError(
                "pooled estimation needs images of one size (one camera mode)"
            )
        PI += pi
        PJ += pj
        KIND += kinds
    return np.array(PI).reshape(-1, 3), np.array(PJ).reshape(-1, 3), KIND, size


def estimate_pooled_from_pairs(PI, PJ, size, fc) -> iac.IACResult:
    w, h = size
    return iac.solve_angular(
        PI,
        PJ,
        w,
        h,
        sigma=float(np.sin(np.deg2rad(fc["vp"]["inlier_deg"]))),
        fov_min_deg=fc["fov_min_deg"],
        fov_max_deg=fc["fov_max_deg"],
        n_starts=fc["n_starts"],
    )


def bootstrap_pooled(PI, PJ, img_of, size, fc, n_boot, seed):
    """Bootstrap over images of the pooled VP estimate -> array of f (failed refits dropped)."""
    rng = np.random.default_rng(seed)
    imgs = np.unique(img_of)
    groups = {i: np.flatnonzero(img_of == i) for i in imgs}
    out = []
    for _ in range(n_boot):
        idx = np.concatenate(
            [groups[i] for i in rng.choice(imgs, size=len(imgs), replace=True)]
        )
        r = estimate_pooled_from_pairs(PI[idx], PJ[idx], size, fc)
        if r.status == "ok":
            out.append(r.f)
    return np.array(out)


def video_pairs(gray_iter, fc):
    """(F, p1, p2) for pairs (t, t + step) of a frame sequence."""
    tv = fc["twoview"]
    feats = [twoview.features(g, tv["n_features"]) for g in gray_iter]
    out = []
    for i in range(len(feats) - tv["step_frames"]):
        r = twoview.fundamental(
            feats[i],
            feats[i + tv["step_frames"]],
            tv["ratio"],
            tv["ransac_px"],
            tv["min_inliers"],
        )
        if r is not None:
            out.append(r)
    return out


def estimate_video_from_pairs(pairs, size, fc) -> twoview.TwoViewResult:
    tv = fc["twoview"]
    w, h = size
    return twoview.estimate(
        pairs,
        w,
        h,
        min_rot_deg=tv["min_rot_deg"],
        min_turning=tv["min_turning"],
        fov_min_deg=fc["fov_min_deg"],
        fov_max_deg=fc["fov_max_deg"],
        n_starts=fc["n_starts"],
        n_boot=tv["n_boot"],
        block=tv["block"],
        max_ci_rel=tv["max_ci_rel"],
        seed=fc["seed"],
    )


def ba_window_obs(gray_iter, fc):
    """KLT tracks of a frame sequence cut into windows: list of (first_frame, end_frame, obs) for ba.calibrate_window."""
    frames = list(gray_iter)
    kc = fc["ba"]
    h, w = frames[0].shape[:2]
    return ba.windows_of(ba.track_klt(frames, kc), len(frames), w, h, kc), (w, h)


def ba_window(obs_w, size, fc) -> ba.WindowResult:
    w, h = size
    return ba.calibrate_window(obs_w, w, h, fc["ba"], fc["fov_min_deg"], fc["fov_max_deg"])


def ba_combine(wins, fc) -> ba.BAResult:
    return ba.combine(wins, fc["ba"]["max_ci_rel"])
