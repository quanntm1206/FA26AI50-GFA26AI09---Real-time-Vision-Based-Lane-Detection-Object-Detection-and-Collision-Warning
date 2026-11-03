"""GPS + IMU speed fusion (1-D Kalman) for offline research analysis."""
from __future__ import annotations

from typing import Sequence

import numpy as np

NOTE = "offline research analysis; not a real-vehicle safety system"


class SpeedKalman:
    """State x = [v, b] (m/s, m/s2). Uninitialised until the first GPS fix."""

    def __init__(
        self,
        q_acc: float,
        q_bias: float,
        r_gps: float,
        v0: float | None = None,
        p0: tuple[float, float] = (25.0, 0.04),
    ) -> None:
        self.q_acc = float(q_acc)
        self.q_bias = float(q_bias)
        self.r_gps = float(r_gps)
        self._p0 = (float(p0[0]), float(p0[1]))
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None
        if v0 is not None:
            self._init(float(v0))

    def _init(self, v: float) -> None:
        self.x = np.array([max(0.0, float(v)), 0.0], dtype=float)
        self.P = np.diag([self._p0[0], self._p0[1]]).astype(float)

    def speed(self) -> float | None:
        if self.x is None:
            return None
        return float(self.x[0])

    def bias(self) -> float | None:
        if self.x is None:
            return None
        return float(self.x[1])

    def predict(self, a_meas: float, dt: float) -> None:
        if self.x is None or self.P is None:
            return
        dt = float(dt)
        if dt <= 0.0:
            return
        a = float(a_meas)
        v, b = float(self.x[0]), float(self.x[1])
        v = max(0.0, v + (a - b) * dt)
        self.x[0] = v
        F = np.array([[1.0, -dt], [0.0, 1.0]], dtype=float)
        Q = np.diag([(self.q_acc * dt) ** 2, (self.q_bias ** 2) * dt])
        self.P = F @ self.P @ F.T + Q

    def update(self, z: float, r: float | None = None) -> None:
        z = float(z)
        if self.x is None or self.P is None:
            self._init(z)
            return
        r_use = float(self.r_gps if r is None else r)
        H = np.array([[1.0, 0.0]], dtype=float)
        S = float((H @ self.P @ H.T).item() + r_use)
        if S <= 0.0:
            return
        K = (self.P @ H.T) / S
        innov = z - float(self.x[0])
        self.x = self.x + (K.flatten() * innov)
        self.x[0] = max(0.0, float(self.x[0]))
        I = np.eye(2)
        self.P = (I - K @ H) @ self.P

    def update_innovation(self, innov: float, r: float | None = None) -> None:
        """Apply a scalar innovation (delayed measurement) to the current state."""
        if self.x is None or self.P is None:
            return
        r_use = float(self.r_gps if r is None else r)
        H = np.array([[1.0, 0.0]], dtype=float)
        S = float((H @ self.P @ H.T).item() + r_use)
        if S <= 0.0:
            return
        K = (self.P @ H.T) / S
        self.x = self.x + (K.flatten() * float(innov))
        self.x[0] = max(0.0, float(self.x[0]))
        I = np.eye(2)
        self.P = (I - K @ H) @ self.P


def _interp_v(hist_t: list[float], hist_v: list[float], t: float) -> float | None:
    if not hist_t:
        return None
    if t <= hist_t[0]:
        return float(hist_v[0])
    if t >= hist_t[-1]:
        return float(hist_v[-1])
    i = int(np.searchsorted(hist_t, t, side="right") - 1)
    if i < 0:
        return float(hist_v[0])
    if i >= len(hist_t) - 1:
        return float(hist_v[-1])
    t0, t1 = hist_t[i], hist_t[i + 1]
    v0, v1 = hist_v[i], hist_v[i + 1]
    if t1 <= t0:
        return float(v0)
    a = (t - t0) / (t1 - t0)
    return float(v0 + a * (v1 - v0))


def fuse_offline(
    t_imu: Sequence[float],
    a_imu: Sequence[float],
    t_gps: Sequence[float],
    v_gps: Sequence[float],
    sigma_gps: float,
    latency_s: float,
    q_acc: float,
    q_bias: float,
    query_t: Sequence[float],
) -> list[float | None]:
    """Merge IMU + delayed GPS in time order; return filter speed at each query_t."""
    r = float(sigma_gps) ** 2 + 0.05 ** 2
    kf = SpeedKalman(q_acc=q_acc, q_bias=q_bias, r_gps=r)

    events: list[tuple[float, int, int]] = []
    for i, t in enumerate(t_imu):
        events.append((float(t), 0, i))
    for i, t in enumerate(t_gps):
        events.append((float(t), 1, i))
    for i, t in enumerate(query_t):
        events.append((float(t), 2, i))
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    hist_t: list[float] = []
    hist_v: list[float] = []
    last_t: float | None = None
    last_a: float = 0.0
    out: list[float | None] = [None] * len(query_t)

    def _push_hist(t: float) -> None:
        sp = kf.speed()
        if sp is None:
            return
        if hist_t and abs(hist_t[-1] - t) < 1e-15:
            hist_v[-1] = sp
        else:
            hist_t.append(t)
            hist_v.append(sp)

    for t, kind, idx in events:
        if kind == 0:
            a = float(a_imu[idx])
            if last_t is not None and kf.speed() is not None:
                kf.predict(a, t - last_t)
            last_t = t
            last_a = a
            _push_hist(t)
        elif kind == 1:
            z = float(v_gps[idx])
            if last_t is not None and kf.speed() is not None and t > last_t:
                kf.predict(last_a, t - last_t)
                last_t = t
                _push_hist(t)
            if kf.speed() is None:
                kf.update(z, r=r)
                last_t = t
                _push_hist(t)
            else:
                t_meas = t - float(latency_s)
                v_hat = _interp_v(hist_t, hist_v, t_meas)
                if v_hat is None:
                    v_hat = float(kf.speed())
                innov = z - float(v_hat)
                kf.update_innovation(innov, r=r)
                last_t = t
                _push_hist(t)
        else:
            if last_t is not None and kf.speed() is not None and t > last_t:
                kf.predict(last_a, t - last_t)
                last_t = t
                _push_hist(t)
            out[idx] = kf.speed()
    return out


def estimate_forward_axis(
    t_acc: Sequence[float],
    acc_xyz: Sequence[Sequence[float]],
    t_gps: Sequence[float],
    v_gps: Sequence[float],
    lowpass_s: float = 2.0,
) -> dict:
    """Estimate vehicle forward axis from IMU + GPS via least squares."""
    t_a = np.asarray(t_acc, dtype=float)
    acc = np.asarray(acc_xyz, dtype=float)
    if acc.ndim != 2 or acc.shape[1] != 3:
        raise ValueError("acc_xyz must be (N, 3)")
    t_g = np.asarray(t_gps, dtype=float)
    v_g = np.asarray(v_gps, dtype=float)
    half = float(lowpass_s) / 2.0
    g_t = np.zeros_like(acc)
    for i, ti in enumerate(t_a):
        m = (t_a >= ti - half) & (t_a <= ti + half)
        if not np.any(m):
            g_t[i] = acc[i]
        else:
            g_t[i] = acc[m].mean(axis=0)
    # representative gravity from the low-passed series (stable subtract)
    g_const = g_t.mean(axis=0)
    lin = acc - g_const

    rows: list[np.ndarray] = []
    targets: list[float] = []
    for i in range(len(t_g) - 1):
        t0, t1 = float(t_g[i]), float(t_g[i + 1])
        dt = t1 - t0
        if dt <= 0.0:
            continue
        m = (t_a > t0) & (t_a <= t1)
        if not np.any(m):
            m = (t_a >= t0) & (t_a <= t1)
        if not np.any(m):
            continue
        rows.append(lin[m].mean(axis=0))
        targets.append((float(v_g[i + 1]) - float(v_g[i])) / dt)
    n = len(targets)
    if n == 0:
        return {
            "axis": np.array([1.0, 0.0, 0.0]),
            "scale": 0.0,
            "r2": 0.0,
            "n": 0,
            "note": NOTE,
        }
    A = np.vstack(rows)
    y = np.asarray(targets, dtype=float)
    Ac = A - A.mean(axis=0)
    yc = y - y.mean()
    U, S, Vt = np.linalg.svd(Ac, full_matrices=False)
    if S.size == 0 or S[0] <= 1e-18:
        w = np.zeros(3)
    else:
        keep = 1
        for k in range(1, len(S)):
            if S[k] / S[0] > 0.05:
                keep = k + 1
            else:
                break
        w = Vt[:keep].T @ ((U[:, :keep].T @ yc) / S[:keep])
    scale = float(np.linalg.norm(w))
    if scale < 1e-12:
        axis = np.array([1.0, 0.0, 0.0])
        r2 = 0.0
    else:
        axis = w / scale
        b = float(y.mean() - A.mean(axis=0) @ w)
        y_hat = A @ w + b
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 0.0
    return {"axis": axis, "scale": scale, "r2": float(r2), "n": n, "note": NOTE}


def sim_imu_from_speed(
    t_s: Sequence[float],
    v_mps: Sequence[float],
    noise_sigma: float,
    bias: float,
    seed: int,
) -> list[float]:
    t = np.asarray(t_s, dtype=float)
    v = np.asarray(v_mps, dtype=float)
    n = len(t)
    if n == 0:
        return []
    a = np.zeros(n, dtype=float)
    if n == 1:
        a[0] = 0.0
    else:
        for i in range(n):
            if i == 0:
                a[i] = (v[1] - v[0]) / (t[1] - t[0]) if t[1] != t[0] else 0.0
            elif i == n - 1:
                a[i] = (v[-1] - v[-2]) / (t[-1] - t[-2]) if t[-1] != t[-2] else 0.0
            else:
                a[i] = (v[i + 1] - v[i - 1]) / (t[i + 1] - t[i - 1]) if t[i + 1] != t[i - 1] else 0.0
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(noise_sigma), size=n)
    return list((a + float(bias) + noise).astype(float))


def speed_error_by_phase(
    t: Sequence[float],
    v_gt: Sequence[float | None],
    v_est: Sequence[float | None],
    startup_s: float = 10.0,
    steady_acc: float = 0.5,
) -> dict:
    """Absolute speed error (km/h) split into startup / transient / steady phases."""
    t_arr = [float(x) for x in t]
    buckets: dict[str, list[float]] = {"startup": [], "transient": [], "steady": []}
    if not t_arr:
        return {k: {"n": 0, "p50": None, "p95": None} for k in buckets}

    t0 = t_arr[0]
    n = len(t_arr)
    a_gt = [0.0] * n
    v_g = [None if x is None else float(x) for x in v_gt]
    for i in range(n):
        if v_g[i] is None:
            continue
        if i == 0 and n > 1 and v_g[1] is not None and t_arr[1] != t_arr[0]:
            a_gt[i] = (float(v_g[1]) - float(v_g[0])) / (t_arr[1] - t_arr[0])
        elif i == n - 1 and n > 1 and v_g[n - 2] is not None and t_arr[-1] != t_arr[-2]:
            a_gt[i] = (float(v_g[-1]) - float(v_g[-2])) / (t_arr[-1] - t_arr[-2])
        elif (
            0 < i < n - 1
            and v_g[i - 1] is not None
            and v_g[i + 1] is not None
            and t_arr[i + 1] != t_arr[i - 1]
        ):
            a_gt[i] = (float(v_g[i + 1]) - float(v_g[i - 1])) / (t_arr[i + 1] - t_arr[i - 1])

    for i, ti in enumerate(t_arr):
        vg, ve = v_gt[i], v_est[i]
        if vg is None or ve is None:
            continue
        err = abs(float(ve) - float(vg)) * 3.6
        if ti - t0 < float(startup_s):
            buckets["startup"].append(err)
        elif abs(a_gt[i]) >= float(steady_acc):
            buckets["transient"].append(err)
        else:
            buckets["steady"].append(err)

    def _summ(xs: list[float]) -> dict:
        if not xs:
            return {"n": 0, "p50": None, "p95": None}
        return {
            "n": len(xs),
            "p50": float(np.percentile(xs, 50)),
            "p95": float(np.percentile(xs, 95)),
        }

    return {k: _summ(v) for k, v in buckets.items()}
