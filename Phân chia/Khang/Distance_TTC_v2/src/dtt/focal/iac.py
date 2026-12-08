"""K from orthogonal vanishing points via the image of the absolute conic (IAC).

Model: K = [[f, 0, cx], [0, f, cy], [0, 0, 1]] (zero skew, square pixels). omega = K^-T K^-1 is, up to scale,
    [[1, 0, -cx], [0, 1, -cy], [-cx, -cy, cx^2 + cy^2 + f^2]]  =  [[w1, 0, w2], [0, w1, w3], [w2, w3, w4]].
Vanishing points v_i, v_j of two orthogonal 3D directions satisfy v_i^T omega v_j = 0 (MVG section 8.8), one linear
equation in w = (w1, w2, w3, w4). Points at infinity (third coordinate 0) need no special case.
Pooling equations of many images of the SAME camera gives A w = 0; w = right singular vector of the smallest singular
value. K follows in closed form: cx = -w2/w1, cy = -w3/w1, f^2 = w4/w1 - cx^2 - cy^2. Nothing is fitted to a known f.

Coordinates are normalised first (x' = (x - c0)/s, c0 = image centre, s = image width) so that the four columns of A
have comparable size; the normalised K' = T K keeps zero skew and square pixels, and K = T^-1 K'.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class IACResult:
    status: str  # "ok" | "degenerate" | "no_solution" | "too_few"
    f: float = float("nan")
    cx: float = float("nan")
    cy: float = float("nan")
    n_eq: int = 0
    sv_ratio: float = float(
        "nan"
    )  # sigma_3 / sigma_1 of the weighted, normalised system (identifiability)
    weights: np.ndarray = field(default=None, repr=False)


def normaliser(width: float, height: float) -> np.ndarray:
    s = float(width)
    return np.array(
        [[1 / s, 0, -0.5 * width / s], [0, 1 / s, -0.5 * height / s], [0, 0, 1.0]]
    )


def constraint_rows(vi: np.ndarray, vj: np.ndarray) -> np.ndarray:
    """Rows of v_i^T omega v_j = 0 for arrays of homogeneous points (n, 3) -> (n, 4)."""
    xi, yi, zi = vi[:, 0], vi[:, 1], vi[:, 2]
    xj, yj, zj = vj[:, 0], vj[:, 1], vj[:, 2]
    return np.stack(
        [xi * xj + yi * yj, xi * zj + zi * xj, yi * zj + zi * yj, zi * zj], axis=1
    )


def _svd(M: np.ndarray):
    """Singular values and the 4 right singular vectors of a (n, 4) matrix without forming an n x n U."""
    if len(M) < 4:
        M = np.vstack([M, np.zeros((4 - len(M), 4))])
    return np.linalg.svd(M, full_matrices=False)


def k_from_w(w: np.ndarray):
    """(f, cx, cy) from omega parameters, or None if the conic is not that of a real camera."""
    if abs(w[0]) < 1e-15:
        return None
    w = w / w[0]
    cx, cy = -w[1], -w[2]
    f2 = w[3] - cx * cx - cy * cy
    if not np.isfinite(f2) or f2 <= 0:
        return None
    return float(np.sqrt(f2)), float(cx), float(cy)


def pair_cosines(
    pairs_i: np.ndarray, pairs_j: np.ndarray, f: float, cx: float, cy: float
) -> np.ndarray:
    """|cos| of the 3D angle between the back-projected directions K^-1 v_i and K^-1 v_j (0 for a truly orthogonal pair)."""
    Ki = np.array([[1 / f, 0, -cx / f], [0, 1 / f, -cy / f], [0, 0, 1.0]])
    a = np.asarray(pairs_i, float) @ Ki.T
    b = np.asarray(pairs_j, float) @ Ki.T
    return np.abs(np.sum(a * b, axis=1)) / (
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    )


def solve_angular(
    pairs_i,
    pairs_j,
    width: float,
    height: float,
    sigma: float,
    fov_min_deg: float,
    fov_max_deg: float,
    n_starts: int,
) -> IACResult:
    """Robust maximum-likelihood-style fit: minimise sum log(1 + (cos/sigma)^2) (Cauchy) over (f, cx, cy).

    Works in angle space, so a pair whose VPs are badly conditioned no longer dominates (unlike the algebraic system),
    and pairs that are not orthogonal get bounded influence. sigma is the angular noise of a VP pair (sin of the VP
    inlier angle); the f search range is the generic field-of-view range, never a known camera.
    """
    from scipy.optimize import minimize

    pi, pj = np.asarray(pairs_i, float), np.asarray(pairs_j, float)
    if len(pi) < 3:
        return IACResult("too_few", n_eq=len(pi))
    f_lo = 0.5 * width / np.tan(np.deg2rad(fov_max_deg) / 2)
    f_hi = 0.5 * width / np.tan(np.deg2rad(fov_min_deg) / 2)

    def J(x):
        c = pair_cosines(pi, pj, np.exp(x[0]), x[1], x[2])
        return float(np.sum(np.log1p((c / sigma) ** 2)))

    best = None
    for f0 in np.geomspace(f_lo, f_hi, n_starts):
        for cy0 in (0.25 * height, 0.5 * height, 0.75 * height):
            r = minimize(
                J,
                [np.log(f0), 0.5 * width, cy0],
                method="Nelder-Mead",
                options={"xatol": 1e-5, "fatol": 1e-9, "maxiter": 4000},
            )
            if best is None or r.fun < best.fun:
                best = r
    f, cx, cy = float(np.exp(best.x[0])), float(best.x[1]), float(best.x[2])
    if not (f_lo <= f <= f_hi and 0 <= cx <= width and 0 <= cy <= height):
        return IACResult("no_solution", n_eq=len(pi))
    return IACResult("ok", f=f, cx=cx, cy=cy, n_eq=len(pi))


def solve(
    pairs_i,
    pairs_j,
    width: float,
    height: float,
    row_weights=None,
    min_sv_ratio: float = 1e-3,
    huber_k: float = 2.0,
    irls_iter: int = 10,
) -> IACResult:
    """K from orthogonal pairs (row k of pairs_i is orthogonal to row k of pairs_j; homogeneous pixel coordinates).

    Each equation is scaled to unit norm and multiplied by row_weights (default 1), then solved by SVD with IRLS Huber
    reweighting on the normalised algebraic residual (robust to some pairs that are not truly orthogonal).
    """
    n = len(pairs_i)
    if n < 3:
        return IACResult("too_few", n_eq=n)
    T = normaliser(width, height)
    vi = (T @ np.asarray(pairs_i, float).T).T
    vj = (T @ np.asarray(pairs_j, float).T).T
    vi /= np.linalg.norm(vi, axis=1, keepdims=True)
    vj /= np.linalg.norm(vj, axis=1, keepdims=True)
    A = constraint_rows(vi, vj)
    norm = np.linalg.norm(A, axis=1)
    keep = norm > 1e-12
    A = A[keep] / norm[keep, None]
    base_w = (
        np.ones(len(A)) if row_weights is None else np.asarray(row_weights, float)[keep]
    )
    if len(A) < 3:
        return IACResult("too_few", n_eq=int(len(A)))
    w_rob = np.ones(len(A))
    for _ in range(max(1, irls_iter)):
        _, s, vt = _svd(A * np.sqrt(base_w * w_rob)[:, None])
        r = np.abs(A @ vt[-1])
        scale = 1.4826 * np.median(r) + 1e-12
        u = r / (huber_k * scale)
        new = np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-12))
        if np.allclose(new, w_rob, atol=1e-6):
            break
        w_rob = new
    _, s, vt = _svd(A * np.sqrt(base_w * w_rob)[:, None])
    ratio = float(s[2] / s[0]) if len(s) >= 3 and s[0] > 0 else 0.0
    if ratio < min_sv_ratio:
        return IACResult("degenerate", n_eq=int(len(A)), sv_ratio=ratio)
    k = k_from_w(vt[-1])
    if k is None:
        return IACResult("no_solution", n_eq=int(len(A)), sv_ratio=ratio)
    fn, cxn, cyn = k
    s0 = float(width)  # back to pixels: K = T^-1 K'
    return IACResult(
        "ok",
        f=fn * s0,
        cx=cxn * s0 + 0.5 * width,
        cy=cyn * s0 + 0.5 * height,
        n_eq=int(len(A)),
        sv_ratio=ratio,
        weights=base_w * w_rob,
    )
