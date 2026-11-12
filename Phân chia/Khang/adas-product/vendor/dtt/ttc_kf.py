# vendored from Distance_TTC_v2@f4c7ada:src/dtt/ttc_kf.py
"""v8: per-track filters for scale-change TTC (protocols/protocol_v8_ttc_kf.json).

State of the main filter (EKF): x = [l, r], l = ln(box scale), r = d l / dt = 1 / TTC (inverse TTC: 0 when not closing,
grows smoothly as the object approaches, so warning thresholds are linear in r).
Exact constant-relative-velocity transition (Z decreases linearly => r grows as r/(1 - rT)):
    r' = r / (1 - r T),   l' = l - ln(1 - r T),   F = [[1, T/(1-rT)], [0, 1/(1-rT)^2]]
Process noise Q = s_a^2 [[T^4/4, T^3/2], [T^3/2, T^2]] with s_a = clip(sigma_a / Z, ...) (relative acceleration / distance).
Measurement m = (ln w + ln h)/2 (or ln h only: pedestrians / riders / boxes touching the image border),
R = sigma_e^2 (1/w^2 + 1/h^2) / 2 (or 2 sigma_e^2 / h^2). Innovation gate: NIS > gate -> measurement skipped (predict only);
re-initialised after `max_skips` skipped frames in a row, on a frame gap > `max_gap`, or when |dm| > ln(max_jump).
Baselines (same interface): LS-N window slope (current method), EMA on the LS-5 rate, alpha-beta, linear KF (r constant).
Warnings from r with hysteresis (on / off thresholds) and a minimum hold time."""

import math

import numpy as np

HEIGHT_ONLY_CLASSES = {
    "Pedestrian",
    "Cyclist",
    "pedestrian",
    "rider",
    "bicycle",
    "motorcycle",
}


class ScaleEKF:
    def __init__(self, p: dict, linear: bool = False):
        self.p, self.linear = p, linear
        self.x = None
        self.P = None
        self.t = None
        self.skips = 0
        self.age = 0

    def _init(self, t, m):
        self.x = np.array([m, 0.0])
        self.P = np.diag([self.p["sigma_l0"] ** 2, self.p["sigma_r0"] ** 2])
        self.t, self.skips, self.age = t, 0, 1

    def step(
        self, t: float, w: float, h: float, z_hint: float, height_only: bool
    ) -> dict:
        """Feed one detection at time t (s). Returns r, its std, TTC and the status of this frame."""
        se = self.p["sigma_e"]
        if height_only or w <= 1:
            m, R = math.log(h), 2 * se**2 / h**2
        else:
            m, R = 0.5 * (math.log(w) + math.log(h)), se**2 * (1 / w**2 + 1 / h**2) / 2
        if self.x is None or (t - self.t) > self.p["max_gap_s"]:
            self._init(t, m)
            return self._out("init")
        T = t - self.t
        l, r = self.x
        rT = min(r * T, self.p["max_rT"])
        if self.linear:
            xp = np.array([l + r * T, r])
            F = np.array([[1.0, T], [0.0, 1.0]])
        else:
            xp = np.array([l - math.log(1 - rT), r / (1 - rT)])
            F = np.array([[1.0, T / (1 - rT)], [0.0, 1 / (1 - rT) ** 2]])
        sa = min(
            max(self.p["sigma_a"] / max(z_hint, 1.0), self.p["sa_min"]),
            self.p["sa_max"],
        )
        Q = sa**2 * np.array([[T**4 / 4, T**3 / 2], [T**3 / 2, T**2]])
        Pp = F @ self.P @ F.T + Q
        self.t = t
        nu = m - xp[0]
        S = Pp[0, 0] + R
        if abs(nu) > math.log(
            self.p["max_jump"]
        ):  # box jumped (occlusion / ID switch): restart the track filter
            self._init(t, m)
            return self._out("reinit_jump")
        if nu * nu / S > self.p["gate_nis"]:
            self.x, self.P = xp, Pp
            self.skips += 1
            if self.skips > self.p["max_skips"]:
                self._init(t, m)
                return self._out("reinit_skips")
            self.age += 1
            return self._out("gated")
        K = Pp[:, 0] / S
        self.x = xp + K * nu
        self.P = Pp - np.outer(K, Pp[0, :])
        self.skips = 0
        self.age += 1
        return self._out("update")

    def _out(self, status):
        r, sr = float(self.x[1]), float(math.sqrt(max(self.P[1, 1], 0.0)))
        return dict(r=r, sigma_r=sr, age=self.age, status=status)


class WindowLS:
    """Current method: least-squares slope of ln h over the last `window` frames, moved to the last frame."""

    def __init__(self, window: int, fps: float):
        self.n, self.dt, self.hist = window, 1.0 / fps, []

    def step(self, frame: int, h: float):
        self.hist = [(f, v) for f, v in self.hist if f > frame - self.n] + [
            (frame, math.log(h))
        ]
        if len(self.hist) < self.n or self.hist[-1][0] - self.hist[0][0] != self.n - 1:
            return None
        t = np.arange(self.n) * self.dt
        y = np.array([v for _, v in self.hist])
        s = float(np.sum((t - t.mean()) * (y - y.mean())) / np.sum((t - t.mean()) ** 2))
        # rate at the window middle -> rate at the last frame under constant closing speed: r_end = r / (1 - r * half)
        half = (self.n - 1) * self.dt / 2
        return s / (1 - s * half) if s * half < 0.9 else s


class AlphaBeta:
    """Fixed-gain alpha-beta filter on [l, r] (steady-state Kalman with constant gains)."""

    def __init__(self, alpha: float, beta: float, fps: float, max_gap_s: float):
        self.a, self.b, self.dt, self.gap = alpha, beta, 1.0 / fps, max_gap_s
        self.l = self.r = self.t = None

    def step(self, t: float, h: float):
        m = math.log(h)
        if self.l is None or t - self.t > self.gap:
            self.l, self.r, self.t = m, 0.0, t
            return None
        T = t - self.t
        self.t = t
        lp = self.l + self.r * T
        res = m - lp
        self.l = lp + self.a * res
        self.r = self.r + self.b / T * res
        return self.r


def ema(prev, x, gamma):
    return x if prev is None else gamma * x + (1 - gamma) * prev


class Hysteresis:
    """Online warning level of ONE track from the rate r (NaN = no estimate): on/off thresholds + minimum hold.
    Up: Warning when r >= 1/warn_s, Critical when r >= 1/critical_s. Down only below the off thresholds
    (1/warn_off_s, 1/critical_off_s) and not within min_hold_s of the last change."""

    def __init__(self, cfg: dict):
        self.on1, self.off1 = 1 / cfg["warn_s"], 1 / cfg["warn_off_s"]
        self.on2, self.off2 = 1 / cfg["critical_s"], 1 / cfg["critical_off_s"]
        self.hold = cfg["min_hold_s"]
        self.cur, self.since = 0, -1e9

    def step(self, x: float, t: float) -> int:
        cur = self.cur
        if x is None or np.isnan(x):
            target = 0
        elif cur == 2:
            target = 2 if x > self.off2 else (1 if x > self.off1 else 0)
        elif cur == 1:
            target = 2 if x >= self.on2 else (1 if x > self.off1 else 0)
        else:
            target = 2 if x >= self.on2 else (1 if x >= self.on1 else 0)
        if target < cur and t - self.since < self.hold:
            target = cur
        if target != cur:
            self.cur, self.since = target, t
        return self.cur


def levels_hysteresis(r, t, cfg: dict):
    """Hysteresis levels of one whole track (batch form of Hysteresis)."""
    h = Hysteresis(cfg)
    return np.array([h.step(x, ti) for x, ti in zip(r, t)], int)


def levels_plain(r, cfg: dict):
    """Same thresholds without hysteresis (comparable to dtt.ttc.warning_level)."""
    r = np.asarray(r, float)
    lvl = np.zeros(len(r), int)
    ok = ~np.isnan(r)
    lvl[ok & (r >= 1 / cfg["warn_s"])] = 1
    lvl[ok & (r >= 1 / cfg["critical_s"])] = 2
    return lvl
