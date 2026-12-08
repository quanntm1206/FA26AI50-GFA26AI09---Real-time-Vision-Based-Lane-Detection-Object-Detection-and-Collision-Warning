"""K from a video by self-calibrating bundle adjustment (Hartley & Zisserman, MVG ch. 18-19; Triggs et al. 1999).

One camera, constant K = [[f, 0, cx], [0, f, cy], [0, 0, 1]], no distortion (rectified frames). The sequence is cut into
non-overlapping windows; in each window KLT tracks are reconstructed with a generic start K (incremental: essential
matrix -> triangulation -> PnP) and then all poses, points AND (f, cx, cy) are refined by minimising the robust
reprojection error (maximum likelihood under Gaussian pixel noise). Unlike the two-view cost, the reprojection error is
a geometric error in pixels, and a window spans many frames, so slow turns add up to a usable rotation.

Pure translation is still degenerate (Sturm 2001): the variance of f from the Gauss-Newton Hessian (Schur complement
over the points) is then huge and the window is rejected. Windows are combined by inverse-variance weighting in log f;
the combined variance is inflated by the Birge ratio when windows disagree more than their errors allow.
Inputs are arrays only (no file, no calibration).
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
import scipy.sparse as sp


@dataclass
class WindowResult:
    status: str  # "ok" | "init_failed" | "no_rotation" | "not_converged" | "out_of_range" | "uncertain"
    f: float = float("nan")
    cx: float = float("nan")
    cy: float = float("nan")
    sigma_logf: float = float("nan")  # std of log f = relative std of f
    rot_deg: float = 0.0
    n_cams: int = 0
    n_pts: int = 0
    rms_px: float = float("nan")
    start_f: float = float("nan")


@dataclass
class BAResult:
    status: str  # "ok" | "too_few_windows" | "unstable"
    f: float = float("nan")
    cx: float = float("nan")
    cy: float = float("nan")
    f_ci95: tuple = (float("nan"), float("nan"))
    n_windows: int = 0
    n_ok: int = 0
    birge: float = float("nan")
    windows: list = field(default_factory=list, repr=False)


# ----------------------------------------------------------------------------- tracks


def track_klt(frames, kc):
    """KLT tracks over a frame list. Returns obs (n, 4) = [frame, track_id, x, y], kept on every kc['kf_step'] frame."""
    h, w = frames[0].shape[:2]
    diag = float(np.hypot(w, h))
    min_dist = max(1.0, kc["min_dist_frac"] * diag)
    lk = dict(winSize=(21, 21), maxLevel=3)
    pts = np.empty((0, 2), np.float32)
    ids = np.empty(0, int)
    next_id = 0
    obs = []

    def replenish(img, pts, ids, next_id):
        mask = np.full((h, w), 255, np.uint8)
        for x, y in pts:
            cv2.circle(mask, (int(x), int(y)), int(min_dist), 0, -1)
        need = kc["max_corners"] - len(pts)
        if need > 0:
            new = cv2.goodFeaturesToTrack(img, need, kc["quality"], min_dist, mask=mask)
            if new is not None:
                new = new.reshape(-1, 2)
                pts = np.vstack([pts, new])
                ids = np.concatenate([ids, np.arange(next_id, next_id + len(new))])
                next_id += len(new)
        return pts, ids, next_id

    prev = frames[0]
    pts, ids, next_id = replenish(prev, pts, ids, next_id)
    obs.append(np.column_stack([np.zeros(len(pts)), ids, pts]))
    for t in range(1, len(frames)):
        cur = frames[t]
        if len(pts):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(
                prev, cur, pts.reshape(-1, 1, 2), None, **lk
            )
            p0, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk)
            p1, p0 = p1.reshape(-1, 2), p0.reshape(-1, 2)
            good = (
                (st.ravel() == 1)
                & (st2.ravel() == 1)
                & (np.linalg.norm(p0 - pts, axis=1) < kc["fb_px"])
                & (p1[:, 0] >= 0)
                & (p1[:, 0] < w)
                & (p1[:, 1] >= 0)
                & (p1[:, 1] < h)
            )
            if good.sum() >= 8:
                F, m = cv2.findFundamentalMat(
                    pts[good], p1[good], cv2.USAC_MAGSAC, kc["ransac_px"], 0.999, 2000
                )
                if m is not None:
                    gi = np.flatnonzero(good)
                    good[gi[m.ravel() == 0]] = False
            pts, ids = p1[good], ids[good]
        if t % kc["kf_step"] == 0:
            pts, ids, next_id = replenish(cur, pts, ids, next_id)
            obs.append(np.column_stack([np.full(len(pts), t), ids, pts]))
        prev = cur
    return np.vstack(obs)


# ----------------------------------------------------------------------------- geometry


def rotate(rv, X):
    """Rotate points X (n, 3) by Rodrigues vectors rv (n, 3)."""
    th = np.linalg.norm(rv, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(th > 1e-12, rv / th, 0.0)
    c, s = np.cos(th), np.sin(th)
    return (
        X * c + np.cross(k, X) * s + k * np.sum(k * X, axis=1, keepdims=True) * (1 - c)
    )


def project(intr, cams, X, ci, pi):
    f, cx, cy = np.exp(intr[0]), intr[1], intr[2]
    Xc = rotate(cams[ci, :3], X[pi]) + cams[ci, 3:]
    z = Xc[:, 2]
    return np.column_stack([f * Xc[:, 0] / z + cx, f * Xc[:, 1] / z + cy]), z


def kmat(f, cx, cy):
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])


# ----------------------------------------------------------------------------- initialisation


def _triangulate(K, pose_a, pose_b, ua, ub):
    Pa = K @ np.hstack([cv2.Rodrigues(pose_a[:3])[0], pose_a[3:, None]])
    Pb = K @ np.hstack([cv2.Rodrigues(pose_b[:3])[0], pose_b[3:, None]])
    Xh = cv2.triangulatePoints(Pa, Pb, ua.T.astype(float), ub.T.astype(float))
    return (Xh[:3] / Xh[3]).T


def _good_points(K, poses, X, uvs):
    """Positive depth and reprojection < 4 px in every given view."""
    ok = np.isfinite(X).all(1)
    for pose, uv in zip(poses, uvs):
        ci = np.zeros(len(X), int)
        p, z = project(
            np.array([np.log(K[0, 0]), K[0, 2], K[1, 2]]),
            pose[None],
            X,
            ci,
            np.arange(len(X)),
        )
        ok &= (z > 0) & (np.linalg.norm(p - uv, axis=1) < 4.0)
    return ok


def initialise(cam, pid, uv, n_cams, K, par_px, min_common=50, min_pnp=15, n_refine=3):
    """Incremental reconstruction of one window with a fixed K. Returns (poses (n,6), X dict pid->xyz) or None."""
    by_cam = [dict() for _ in range(n_cams)]
    for c, p, i in zip(cam, pid, range(len(cam))):
        by_cam[c][p] = i

    def common(a, b):
        ks = np.array(sorted(by_cam[a].keys() & by_cam[b].keys()))
        if len(ks) == 0:
            return ks, None, None
        return ks, uv[[by_cam[a][k] for k in ks]], uv[[by_cam[b][k] for k in ks]]

    j = None
    for b in range(2, n_cams):
        ks, ua, ub = common(0, b)
        if len(ks) < min_common:
            break
        j = b
        if np.median(np.linalg.norm(ua - ub, axis=1)) >= par_px:
            break
    if j is None:
        return None
    ks, ua, ub = common(0, j)
    E, m = cv2.findEssentialMat(ua, ub, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3):
        return None
    _, R, t, m = cv2.recoverPose(E, ua, ub, K, mask=m)
    poses = np.full((n_cams, 6), np.nan)
    poses[0] = 0.0
    poses[j] = np.concatenate([cv2.Rodrigues(R)[0].ravel(), t.ravel()])
    X = _triangulate(K, poses[0], poses[j], ua, ub)
    ok = _good_points(K, [poses[0], poses[j]], X, [ua, ub]) & (m.ravel() > 0)
    pts3 = {int(k): X[i] for i, k in enumerate(ks) if ok[i]}
    if len(pts3) < min_pnp:
        return None
    order = list(range(j - 1, 0, -1)) + list(range(j + 1, n_cams))
    for c in order:
        ks = [k for k in by_cam[c] if k in pts3]
        if len(ks) < min_pnp:
            if c > j:
                poses = poses[:c]
                break
            return None
        Xo = np.array([pts3[k] for k in ks])
        uo = uv[[by_cam[c][k] for k in ks]]
        nb = c + 1 if c < j else c - 1
        rv0, t0 = poses[nb, :3].copy(), poses[nb, 3:].copy()
        okp, rv, tv, inl = cv2.solvePnPRansac(
            Xo, uo, K, None, rv0.reshape(3, 1), t0.reshape(3, 1), True, 200, 2.0, 0.999
        )
        if not okp or inl is None or len(inl) < min_pnp:
            if c > j:
                poses = poses[:c]
                break
            return None
        poses[c] = np.concatenate([rv.ravel(), tv.ravel()])
        # triangulate new tracks between c and the farthest posed view that sees them
        posed = [a for a in range(len(poses)) if np.isfinite(poses[a, 0]) and a != c]
        for k in by_cam[c]:
            if k in pts3:
                continue
            seen = [a for a in posed if k in by_cam[a]]
            if not seen:
                continue
            a = max(seen, key=lambda q: abs(q - c))
            Xn = _triangulate(
                K, poses[a], poses[c], uv[[by_cam[a][k]]], uv[[by_cam[c][k]]]
            )
            if _good_points(
                K, [poses[a], poses[c]], Xn, [uv[[by_cam[a][k]]], uv[[by_cam[c][k]]]]
            )[0]:
                pts3[int(k)] = Xn[0]
    n = len(poses)
    if n < 3 or not np.isfinite(poses).all():
        return None
    # alternate multi-view triangulation of every track and PnP of every camera (removes the incremental drift)
    for _ in range(n_refine):
        pts3 = triangulate_all(K, poses, by_cam, uv)
        if len(pts3) < min_pnp:
            return None
        for c in range(1, n):
            ks = [k for k in by_cam[c] if k in pts3]
            if len(ks) < min_pnp:
                return None
            Xo = np.array([pts3[k] for k in ks])
            uo = uv[[by_cam[c][k] for k in ks]]
            okp, rv, tv, inl = cv2.solvePnPRansac(
                Xo, uo, K, None, poses[c, :3].reshape(3, 1).copy(), poses[c, 3:].reshape(3, 1).copy(),
                True, 200, 2.0, 0.999,
            )
            okp = okp and inl is not None and len(inl) >= min_pnp
            if okp:  # refine on the inliers only
                inl = inl.ravel()
                okp, rv, tv = cv2.solvePnP(Xo[inl], uo[inl], K, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
            if okp:
                poses[c] = np.concatenate([rv.ravel(), tv.ravel()])
    pts3 = triangulate_all(K, poses, by_cam, uv)
    return poses, pts3, j


def triangulate_all(K, poses, by_cam, uv, max_px=4.0, min_angle_deg=0.5):
    """Linear multi-view triangulation of every track seen by >= 2 posed cameras; keeps points in front of every
    camera, with reprojection < max_px in every view and a triangulation angle >= min_angle_deg."""
    n = len(poses)
    Rs = [cv2.Rodrigues(poses[c, :3])[0] for c in range(n)]
    Ps = [K @ np.hstack([Rs[c], poses[c, 3:, None]]) for c in range(n)]
    centres = [-Rs[c].T @ poses[c, 3:] for c in range(n)]
    tracks = {}
    for c in range(n):
        for k, i in by_cam[c].items():
            tracks.setdefault(k, []).append((c, i))
    out = {}
    cos_min = np.cos(np.deg2rad(min_angle_deg))
    for k, lst in tracks.items():
        # drop the worst observation while one reprojects worse than max_px (a bad track point does not kill
        # the whole track), up to 30 % of its observations
        for _ in range(1 + max(1, int(0.3 * len(lst)))):
            if len(lst) < 2:
                break
            A = np.vstack(
                [np.vstack([uv[i, 0] * Ps[c][2] - Ps[c][0], uv[i, 1] * Ps[c][2] - Ps[c][1]]) for c, i in lst]
            )
            Xh = np.linalg.svd(A)[2][-1]
            if abs(Xh[3]) < 1e-12:
                lst = []
                break
            X = Xh[:3] / Xh[3]
            err = []
            for c, i in lst:
                xc = Rs[c] @ X + poses[c, 3:]
                if xc[2] <= 0:
                    err.append(np.inf)
                    continue
                p = K @ xc
                err.append(np.hypot(p[0] / p[2] - uv[i, 0], p[1] / p[2] - uv[i, 1]))
            err = np.array(err)
            if err.max() <= max_px:
                break
            lst = [o for q, o in enumerate(lst) if q != int(np.argmax(err))]
        else:
            continue
        if len(lst) < 2 or err.max() > max_px:
            continue
        a, b = centres[lst[0][0]] - X, centres[lst[-1][0]] - X
        if a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12) > cos_min:
            continue
        out[int(k)] = X
    return out


# ----------------------------------------------------------------------------- bundle adjustment


def _huber(r, k):
    """Huber cost per residual norm r and IRLS weight."""
    rho = np.where(r <= k, 0.5 * r**2, k * r - 0.5 * k**2)
    w = np.where(r <= k, 1.0, k / np.maximum(r, 1e-12))
    return rho, w


class _Problem:
    """Observations of one window: camera index ci (camera 0 is the gauge, fixed), point index pi, pixel uv."""

    def __init__(self, ci, pi, uv, n_cams, n_pts, j_ref):
        self.ci, self.pi, self.uv = ci, pi, uv
        self.nc, self.np_, self.j = n_cams, n_pts, j_ref

    def split(self, x):
        intr = x[:3]
        cams = np.vstack([np.zeros(6), x[3 : 3 + 6 * (self.nc - 1)].reshape(-1, 6)])
        X = x[3 + 6 * (self.nc - 1) :].reshape(-1, 3)
        return intr, cams, X

    def cost(self, x, k):
        intr, cams, X = self.split(x)
        p, z = project(intr, cams, X, self.ci, self.pi)
        r = np.linalg.norm(p - self.uv, axis=1)
        r = np.where(z > 0, r, 1e6)
        return float(_huber(r, k)[0].sum())

    def _linearise(self, x, free, k):
        """Weighted residuals and Jacobians (analytic; rotations updated as R <- exp([d]x) R)."""
        intr, cams, X = self.split(x)
        f = np.exp(intr[0])
        Rs = np.array([cv2.Rodrigues(c[:3])[0] for c in cams])
        R = Rs[self.ci]
        RX = np.einsum("nij,nj->ni", R, X[self.pi])
        Xc = RX + cams[self.ci, 3:]
        iz = 1.0 / Xc[:, 2]
        u = f * Xc[:, 0] * iz + intr[1]
        v = f * Xc[:, 1] * iz + intr[2]
        e = np.column_stack([u, v]) - self.uv
        rho, w = _huber(np.linalg.norm(e, axis=1), k)
        sw = np.sqrt(w)[:, None, None]
        m = len(e)
        D = np.zeros((m, 2, 3))  # d(u, v) / d Xc
        D[:, 0, 0] = f * iz
        D[:, 0, 2] = -f * Xc[:, 0] * iz**2
        D[:, 1, 1] = f * iz
        D[:, 1, 2] = -f * Xc[:, 1] * iz**2
        S = np.zeros((m, 3, 3))  # -[RX]x
        S[:, 0, 1], S[:, 0, 2] = RX[:, 2], -RX[:, 1]
        S[:, 1, 0], S[:, 1, 2] = -RX[:, 2], RX[:, 0]
        S[:, 2, 0], S[:, 2, 1] = RX[:, 1], -RX[:, 0]
        Jc = np.concatenate([D @ S, D], axis=2) * sw  # (m, 2, 6)
        Jp = (D @ R) * sw  # (m, 2, 3)
        Ji = np.zeros((m, 2, 3))
        Ji[:, 0, 0], Ji[:, 1, 0] = f * Xc[:, 0] * iz, f * Xc[:, 1] * iz
        Ji[:, 0, 1], Ji[:, 1, 2] = 1.0, 1.0
        Ji = (Ji * sw)[:, :, free]
        ew = e * sw[:, :, 0]
        return ew, Jc, Jp, Ji, float(rho.sum())

    def _normal(self, x, free, k):
        ew, Jc, Jp, Ji, cost = self._linearise(x, free, k)
        m, nf = len(ew), int(np.sum(free))
        na = nf + 6 * (self.nc - 1)
        rows = np.repeat(np.arange(2 * m), 1).reshape(m, 2)
        # sparse Ja (2m x na): free intrinsics + moving cameras
        mv = self.ci > 0
        r_l, c_l, d_l = [], [], []
        for a in range(2):
            if nf:
                r_l.append(np.repeat(rows[:, a], nf))
                c_l.append(np.tile(np.arange(nf), m))
                d_l.append(Ji[:, a, :].ravel())
            r_l.append(np.repeat(rows[mv, a], 6))
            c_l.append((nf + 6 * (self.ci[mv] - 1))[:, None].repeat(6, 1).ravel() + np.tile(np.arange(6), mv.sum()))
            d_l.append(Jc[mv, a, :].ravel())
        Ja = sp.csr_matrix((np.concatenate(d_l), (np.concatenate(r_l), np.concatenate(c_l))), shape=(2 * m, na))
        Jps = sp.csr_matrix(
            (
                Jp.reshape(m * 2, 3).ravel(),
                (np.repeat(np.arange(2 * m), 3), (3 * self.pi)[:, None].repeat(2, 1).ravel().repeat(3) + np.tile(np.arange(3), 2 * m)),
            ),
            shape=(2 * m, 3 * self.np_),
        )
        e = ew.ravel()
        Haa = (Ja.T @ Ja).toarray()
        ga = Ja.T @ e
        Hap = (Ja.T @ Jps).toarray()
        Hpp = np.zeros((self.np_, 3, 3))
        np.add.at(Hpp, self.pi, np.einsum("nai,naj->nij", Jp, Jp))
        gp = np.zeros((self.np_, 3))
        np.add.at(gp, self.pi, np.einsum("nai,na->ni", Jp, ew))
        return Haa, ga, Hap, Hpp, gp, cost, na

    def _schur(self, Haa, Hap, Hpp, lam):
        """Reduced camera system S = Haa - Hap Hpp^-1 Hap^T (Hap dense, na x 3 n_pts; Hpp block diagonal)."""
        Hpp_d = Hpp + lam * np.einsum("nii->ni", Hpp)[:, :, None] * np.eye(3) + 1e-9 * np.eye(3)
        inv = np.linalg.inv(Hpp_d)
        na = Hap.shape[0]
        T = np.einsum("anj,nij->ani", Hap.reshape(na, self.np_, 3), inv).reshape(na, -1)
        S = Haa + lam * np.diag(np.diag(Haa)) - T @ Hap.T
        return S, inv, T

    def _apply(self, x, free, da, dp):
        nf = int(np.sum(free))
        y = x.copy()
        y[:3][free] += da[:nf]
        cams = y[3 : 3 + 6 * (self.nc - 1)].reshape(-1, 6)
        dc = da[nf:].reshape(-1, 6)
        for c in range(len(cams)):
            R = cv2.Rodrigues(dc[c, :3])[0] @ cv2.Rodrigues(cams[c, :3])[0]
            cams[c, :3] = cv2.Rodrigues(R)[0].ravel()
        cams[:, 3:] += dc[:, 3:]
        y[3 + 6 * (self.nc - 1) :] += dp.ravel()
        # scale gauge: |t_j| = 1 (cost is invariant to a global scale)
        s = 1.0 / max(1e-12, np.linalg.norm(cams[self.j - 1, 3:]))
        cams[:, 3:] *= s
        y[3 + 6 * (self.nc - 1) :] *= s
        return y

    def lm(self, x, free, k, max_iter):
        """Levenberg-Marquardt with the points eliminated by the Schur complement. free: bool mask over (log f, cx, cy).
        Returns (x, robust cost, covariance of the free intrinsics, converged)."""
        free = np.asarray(free, bool)
        lam = 1e-4
        cost = self.cost(x, k)
        converged = False
        for _ in range(max_iter):
            Haa, ga, Hap, Hpp, gp, _, na = self._normal(x, free, k)
            improved = False
            while lam < 1e8:
                S, inv, T = self._schur(Haa, Hap, Hpp, lam)
                rhs = -(ga - T @ gp.ravel())
                try:
                    da = np.linalg.solve(S + 1e-12 * np.eye(na), rhs)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                dp = np.einsum("nij,nj->ni", inv, -gp - (Hap.T @ da).reshape(-1, 3))
                y = self._apply(x, free, da, dp)
                cy = self.cost(y, k)
                if cy < cost:
                    rel = (cost - cy) / max(cost, 1e-12)
                    x, cost, lam = y, cy, max(lam / 3, 1e-9)
                    improved = True
                    break
                lam *= 4
            if not improved or rel < 1e-7:
                converged = True
                break
        Haa, ga, Hap, Hpp, gp, _, na = self._normal(x, free, k)
        S, _, _ = self._schur(Haa, Hap, Hpp, 0.0)
        m = len(self.ci)
        s2 = 2 * cost / max(1, 2 * m - na - 3 * self.np_)
        nf = int(free.sum())
        if not nf:
            return x, cost, np.zeros((0, 0)), converged
        # fix the scale gauge by removing the largest translation component of camera j (f is gauge invariant);
        # a plain pseudo-inverse would cut an unidentifiable direction and report a variance of 0
        _, cams, _ = self.split(x)
        g = nf + 6 * (self.j - 1) + 3 + int(np.argmax(np.abs(cams[self.j, 3:])))
        keep = np.r_[0:g, g + 1 : na]
        Sr = S[np.ix_(keep, keep)]
        d = np.sqrt(np.clip(np.diag(Sr), 1e-300, None))
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            Sn = Sr / d[:, None] / d[None, :]  # Jacobi scaling before the condition test
        if not np.all(np.isfinite(Sn)) or np.linalg.cond(Sn) > 1e12:
            return x, cost, np.full((nf, nf), np.inf), converged
        cov = (np.linalg.inv(Sn) / d[:, None] / d[None, :])[:nf, :nf] * s2
        return x, cost, cov, converged


def calibrate_window(obs_w, width, height, kc, fov_min_deg, fov_max_deg):
    """obs_w: (n, 4) [cam 0..n_cams-1, track id, x, y] of one window. Self-calibrating BA, best of generic starts."""
    cam = obs_w[:, 0].astype(int)
    tid = obs_w[:, 1].astype(int)
    uv = obs_w[:, 2:4].astype(np.float64)
    n_cams = int(cam.max()) + 1
    # keep tracks seen on >= min_track_len keyframes; cap their number by an even subsample over track ids
    # (ids follow creation time; keeping the longest tracks would keep only distant, low-parallax points)
    u, cnt = np.unique(tid, return_counts=True)
    keep = u[cnt >= kc["min_track_len"]]
    if len(keep) > kc["max_points"]:
        keep = keep[np.linspace(0, len(keep) - 1, kc["max_points"]).astype(int)]
    sel = np.isin(tid, keep)
    cam, tid, uv = cam[sel], tid[sel], uv[sel]
    diag = float(np.hypot(width, height))
    f_lo = 0.5 * width / np.tan(np.deg2rad(fov_max_deg) / 2)
    f_hi = 0.5 * width / np.tan(np.deg2rad(fov_min_deg) / 2)
    best = None
    for fov in kc["starts_fov_deg"]:
        f0 = 0.5 * width / np.tan(np.deg2rad(fov) / 2)
        K0 = kmat(f0, 0.5 * width, 0.5 * height)
        init = initialise(cam, tid, uv, n_cams, K0, kc["init_parallax_frac"] * diag)
        if init is None:
            continue
        poses, pts3, j = init
        nc = len(poses)
        pids = np.array(sorted(pts3))
        pmap = {k: i for i, k in enumerate(pids)}
        use = (cam < nc) & np.isin(tid, pids)
        ci, uvw = cam[use], uv[use]
        pi = np.array([pmap[k] for k in tid[use]])
        # drop points with < 2 observations in the posed cameras
        c2 = np.bincount(pi, minlength=len(pids))
        ok = c2[pi] >= 2
        ci, pi, uvw = ci[ok], pi[ok], uvw[ok]
        live = np.unique(pi)
        remap = -np.ones(len(pids), int)
        remap[live] = np.arange(len(live))
        pi = remap[pi]
        X0 = np.array([pts3[k] for k in pids[live]])
        # normalise the scale so that |t_j| = 1 (the gauge residual)
        s = 1.0 / max(1e-9, np.linalg.norm(poses[j, 3:]))
        poses = poses.copy()
        poses[:, 3:] *= s
        X0 = X0 * s
        prob = _Problem(ci, pi, uvw, nc, len(live), j)
        x0 = np.concatenate(
            [[np.log(f0), 0.5 * width, 0.5 * height], poses[1:].ravel(), X0.ravel()]
        )
        try:
            res = _refine(prob, x0, uvw, ci, pi, live, nc, j, kc)
        except (np.linalg.LinAlgError, ValueError):
            continue  # numerical failure of this start (e.g. a point behind a camera): treated like a failed init
        if res is None:
            continue
        prob2, xC, cC, cov, conv = res
        score = cC / len(prob2.ci)  # mean robust cost per kept observation
        if best is None or score < best[0]:
            best = (score, fov, prob2, xC, cov, conv)
    if best is None:
        return WindowResult("init_failed")
    return _window_result(best, width, height, f_lo, f_hi, kc)


def _refine(prob, x0, uvw, ci, pi, live, nc, j, kc):
    k, it = kc["huber_px"], kc["max_iter"]
    xA, _, _, _ = prob.lm(x0, [False, False, False], k, it)  # fixed generic K: clean the start
    xB, _, _, _ = prob.lm(xA, [True, True, True], k, it)  # free K
    # remove gross outliers (after K is free, so the removal is not decided by the start K), refit
    intr, cams, X = prob.split(xB)
    p, z = project(intr, cams, X, ci, pi)
    e = np.linalg.norm(p - uvw, axis=1)
    good = (e < kc["outlier_px"]) & (z > 0)
    cnt2 = np.bincount(pi[good], minlength=len(live))
    good &= cnt2[pi] >= 2
    live2 = np.unique(pi[good])
    remap2 = -np.ones(len(live), int)
    remap2[live2] = np.arange(len(live2))
    prob2 = _Problem(ci[good], remap2[pi[good]], uvw[good], nc, len(live2), j)
    x1 = np.concatenate([xB[: 3 + 6 * (nc - 1)], X[live2].ravel()])
    xC, cC, cov, conv = prob2.lm(x1, [True, True, True], k, it)
    return prob2, xC, cC, cov, conv


def _window_result(best, width, height, f_lo, f_hi, kc):
    score, fov, prob, x, C, conv = best
    intr, cams, X = prob.split(x)
    f, cx, cy = float(np.exp(intr[0])), float(intr[1]), float(intr[2])
    rot = float(np.degrees(np.max(np.linalg.norm(cams[:, :3], axis=1))))
    sig = float(np.sqrt(C[0, 0])) if np.isfinite(C[0, 0]) and C[0, 0] > 0 else float("inf")
    p, _ = project(intr, cams, X, prob.ci, prob.pi)
    rms = float(np.sqrt(np.mean(np.sum((p - prob.uv) ** 2, axis=1))))
    out = WindowResult(
        "ok", f, cx, cy, sig, rot, prob.nc, prob.np_, rms, 0.5 * width / np.tan(np.deg2rad(fov) / 2)
    )
    if rot < kc["min_rot_deg"]:
        out.status = "no_rotation"
    elif not conv:
        out.status = "not_converged"
    elif not (f_lo * 1.001 < f < f_hi * 0.999 and 0 <= cx <= width and 0 <= cy <= height):
        out.status = "out_of_range"
    elif not sig <= kc["max_win_sigma_rel"]:
        out.status = "uncertain"
    return out


def turn_profile(obs, n_kf, width, height, min_common=20):
    """Camera orientation per keyframe (world-to-camera rotations) chained from consecutive keyframe essential
    matrices with a generic 90 deg K. Used only to PLACE windows on turns; the BA decides with its own rotation."""
    K = kmat(0.5 * width, 0.5 * width, 0.5 * height)
    kf = obs[:, 0].astype(int)
    by = [dict() for _ in range(n_kf)]
    for i, (c, k) in enumerate(zip(kf, obs[:, 1].astype(int))):
        by[c][k] = i
    Rs = [np.eye(3)]
    for t in range(n_kf - 1):
        ks = list(by[t].keys() & by[t + 1].keys())
        R = np.eye(3)
        if len(ks) >= min_common:
            a = obs[[by[t][k] for k in ks], 2:4]
            b = obs[[by[t + 1][k] for k in ks], 2:4]
            E, m = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
            if E is not None and E.shape == (3, 3):
                _, R, _, _ = cv2.recoverPose(E, a, b, K, mask=m)
        Rs.append(R @ Rs[-1])
    return np.array(Rs)


def windows_of(obs, n_frames, width, height, kc):
    """Non-overlapping windows of win_frames placed greedily on the largest turns: candidates start every
    win_frames / 6 frames, scored by the largest rotation (generic K) between their first and any later keyframe.
    Returns [(first_frame, end_frame, obs with frame -> keyframe index within the window)]."""
    st, wf = kc["kf_step"], kc["win_frames"]
    o = obs.copy()
    o[:, 0] = o[:, 0] // st
    n_kf = int(o[:, 0].max()) + 1
    Rs = turn_profile(o, n_kf, width, height)
    wk = wf // st
    cands = []
    for a in range(0, max(1, n_kf - kc["min_win_frames"] // st + 1), max(1, wk // 6)):
        b = min(n_kf, a + wk)
        if (b - a) * st < kc["min_win_frames"]:
            continue
        rel = np.einsum("nij,kj->nik", Rs[a:b], Rs[a])  # R_t R_a^T
        ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        cands.append((float(ang.max()), a, b))
    taken, out = [], []
    for ang, a, b in sorted(cands, reverse=True):
        if any(a < tb and ta < b for ta, tb in taken):
            continue
        if ang < kc["min_rot_deg"] and out:
            break  # keep at most one window below the rotation threshold (it is reported, then rejected)
        taken.append((a, b))
        m = (o[:, 0] >= a) & (o[:, 0] < b)
        w = o[m].copy()
        w[:, 0] -= a
        out.append((a * st, b * st, w, ang))
    out.sort(key=lambda q: q[0])
    return [(a, b, w) for a, b, w, _ in out]


def combine(wins, max_ci_rel) -> BAResult:
    ok = [w for w in wins if w.status == "ok"]
    if not ok:
        return BAResult("too_few_windows", n_windows=len(wins), windows=wins)
    lf = np.log([w.f for w in ok])
    wt = 1.0 / np.array([w.sigma_logf for w in ok]) ** 2
    m = float(np.sum(wt * lf) / wt.sum())
    se = float(np.sqrt(1.0 / wt.sum()))
    birge = 1.0
    if len(ok) >= 2:
        chi2 = float(np.sum(wt * (lf - m) ** 2))
        birge = max(1.0, np.sqrt(chi2 / (len(ok) - 1)))
    se *= birge
    cx = float(np.sum(wt * [w.cx for w in ok]) / wt.sum())
    cy = float(np.sum(wt * [w.cy for w in ok]) / wt.sum())
    ci = (float(np.exp(m - 1.96 * se)), float(np.exp(m + 1.96 * se)))
    status = "ok" if 1.96 * se <= max_ci_rel else "unstable"
    return BAResult(
        status, float(np.exp(m)), cx, cy, ci, len(wins), len(ok), float(birge), wins
    )


def estimate(frames, kc, fov_min_deg, fov_max_deg) -> BAResult:
    """frames: grey images of ONE camera in time order."""
    h, w = frames[0].shape[:2]
    obs = track_klt(frames, kc)
    wins = [
        calibrate_window(o, w, h, kc, fov_min_deg, fov_max_deg)
        for _, _, o in windows_of(obs, len(frames), w, h, kc)
    ]
    return combine(wins, kc["max_ci_rel"])
