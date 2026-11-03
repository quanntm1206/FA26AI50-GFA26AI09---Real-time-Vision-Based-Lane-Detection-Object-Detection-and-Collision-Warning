"""K from frame pairs of one camera: E = K^T F K must have two equal non-zero singular values (Huang & Faugeras 1989).

Cost (Mendonca & Cipolla, CVPR 1999): C(K) = mean over pairs of (s1 - s2) / (s1 + s2), s = singular values of K^T F K.
It is minimal at the true K. Pure translation makes every K^T F K skew-symmetric (two equal singular values for ANY K,
Sturm 2001), so only pairs with rotation carry information about K; pairs are ranked by the rotation angle recovered
from E at the current K estimate (first pass: generic 90 deg field of view, nothing camera-specific), then re-ranked.
f, cx, cy are estimated jointly (multi-start Nelder-Mead over the generic field-of-view range); uncertainty by a
block bootstrap over pairs.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import minimize


@dataclass
class TwoViewResult:
    status: str  # "ok" | "too_few_pairs" | "unstable"
    f: float = float("nan")
    cx: float = float("nan")
    cy: float = float("nan")
    n_pairs: int = 0
    n_turning: int = 0
    f_ci95: tuple = (float("nan"), float("nan"))
    boot_f: np.ndarray = field(default=None, repr=False)


def features(gray: np.ndarray, n_features: int):
    return cv2.SIFT_create(nfeatures=n_features).detectAndCompute(gray, None)


def fundamental(fa, fb, ratio: float, ransac_px: float, min_inliers: int):
    """F (unit Frobenius norm) and inlier points of one pair, or None."""
    (k1, d1), (k2, d2) = fa, fb
    if d1 is None or d2 is None or len(k1) < min_inliers or len(k2) < min_inliers:
        return None
    m = [
        a
        for a, b in (
            x for x in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2) if len(x) == 2
        )
        if a.distance < ratio * b.distance
    ]
    if len(m) < min_inliers:
        return None
    p1 = np.float64([k1[a.queryIdx].pt for a in m])
    p2 = np.float64([k2[a.trainIdx].pt for a in m])
    F, mask = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, ransac_px, 0.999, 10000)
    if F is None or F.shape != (3, 3) or mask is None or mask.sum() < min_inliers:
        return None
    inl = mask.ravel() > 0
    return F / np.linalg.norm(F), p1[inl], p2[inl]


def kmat(f, cx, cy):
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])


def pair_cost(F: np.ndarray, K: np.ndarray) -> float:
    s = np.linalg.svd(K.T @ F @ K, compute_uv=False)
    return float((s[0] - s[1]) / (s[0] + s[1]))


def rotation_deg(F, p1, p2, K) -> float:
    _, R, _, _ = cv2.recoverPose(K.T @ F @ K, p1, p2, K)
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))


def _fit(Fs, width, height, f_lo, f_hi, n_starts):
    def J(x):
        K = kmat(np.exp(x[0]), x[1], x[2])
        return float(np.mean([pair_cost(F, K) for F in Fs]))

    best = None
    for f0 in np.geomspace(f_lo, f_hi, n_starts):
        r = minimize(
            J,
            [np.log(f0), 0.5 * width, 0.5 * height],
            method="Nelder-Mead",
            options={"xatol": 1e-5, "fatol": 1e-10, "maxiter": 4000},
        )
        if best is None or r.fun < best.fun:
            best = r
    f, cx, cy = float(np.exp(best.x[0])), float(best.x[1]), float(best.x[2])
    inside = f_lo <= f <= f_hi and 0 <= cx <= width and 0 <= cy <= height
    return (f, cx, cy) if inside else None


def estimate(
    pairs: list,
    width: int,
    height: int,
    min_rot_deg: float,
    min_turning: int,
    fov_min_deg: float,
    fov_max_deg: float,
    n_starts: int,
    n_boot: int,
    block: int,
    max_ci_rel: float,
    seed: int,
) -> TwoViewResult:
    """pairs: list of (F, p1, p2) from ONE camera, in time order."""
    f_lo = 0.5 * width / np.tan(np.deg2rad(fov_max_deg) / 2)
    f_hi = 0.5 * width / np.tan(np.deg2rad(fov_min_deg) / 2)
    if not pairs:
        return TwoViewResult("too_few_pairs")
    K = kmat(
        0.5 * width / np.tan(np.deg2rad(45.0)), 0.5 * width, 0.5 * height
    )  # generic 90 deg start
    sel = []
    for _ in range(2):  # rank by rotation, fit, re-rank with the new K
        rot = np.array([rotation_deg(F, a, b, K) for F, a, b in pairs])
        sel = np.flatnonzero(rot >= min_rot_deg)
        if len(sel) < min_turning:
            return TwoViewResult(
                "too_few_pairs", n_pairs=len(pairs), n_turning=int(len(sel))
            )
        fit = _fit([pairs[i][0] for i in sel], width, height, f_lo, f_hi, n_starts)
        if fit is None:
            return TwoViewResult(
                "unstable", n_pairs=len(pairs), n_turning=int(len(sel))
            )
        K = kmat(*fit)
    f, cx, cy = fit
    # block bootstrap over the selected pairs (consecutive pairs are correlated)
    rng = np.random.default_rng(seed)
    blocks = [sel[i : i + block] for i in range(0, len(sel), block)]
    boot = []
    for _ in range(n_boot):
        pick = [blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]
        idx = np.concatenate(pick)
        b = _fit(
            [pairs[i][0] for i in idx], width, height, f_lo, f_hi, max(2, n_starts // 2)
        )
        if b is not None:
            boot.append(b[0])
    boot = np.array(boot)
    ci = (
        (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
        if len(boot) >= 10
        else (np.nan, np.nan)
    )
    status = (
        "ok"
        if np.isfinite(ci[0]) and (ci[1] - ci[0]) / (2 * f) <= max_ci_rel
        else "unstable"
    )
    return TwoViewResult(
        status,
        f,
        cx,
        cy,
        n_pairs=len(pairs),
        n_turning=int(len(sel)),
        f_ci95=ci,
        boot_f=boot,
    )
