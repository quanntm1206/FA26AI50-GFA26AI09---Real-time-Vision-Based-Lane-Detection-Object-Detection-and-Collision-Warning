"""v11 step 3a: object TTC from per-object depth (FUc+R, dtt.v11.head) instead of / next to the box-scale cue.

Two online per-track filters, same call style as dtt.ttc_kf.ScaleEKF (one instance per track, frames fed in time order):

DepthEKF   state x = [y, rho], y = ln Z, rho = dy/dt (constant velocity in ln Z; rho < 0 when the object approaches).
           Measurement: ln Z of FUc+R with variance sigma^2, sigma = hypot(kappa * sigma_head, floor).
           TTC = -1 / rho (approaching). Between two frames dt apart the scale change is alpha_hat = Z_{t+dt} / Z_t = exp(dt * rho).
           r = (1 - alpha_hat) / dt is returned as well: with it log(1 - dt r) = dt rho, so the project MiD (dtt/ttc_kf conventions,
           scripts/75_ttc_kf.py metrics) and the warning thresholds on r = 1/TTC apply unchanged.

HybridEKF  EKF-h state [l, r] of dtt.ttc_kf.ScaleEKF (l = ln box scale, r = 1/TTC, exact constant-relative-velocity transition,
           same Q, same innovation gate / re-init rules, same box-height measurement) PLUS a track-constant nuisance offset c with
           ln Z = c - l (c = ln(fy * H_eff) of the object, unknown). Second measurement type: ln Z of FUc+R, y = c - l + noise.
           With the depth measurement switched off (sigma = inf / NaN) it is exactly ScaleEKF.

Both are NaN-safe: a missing / non-finite measurement only predicts (status "missing"); a time gap > max_gap_s re-initialises.
Parameter dict p uses the keys of config v8.kf (sigma_e, sigma_a, sigma_l0, sigma_r0, sa_min, sa_max, gate_nis, max_skips, max_jump,
max_gap_s, max_rT, min_age) plus alpha_dt (frame period of the r / alpha output, s)."""

import math

import numpy as np

from ..ttc_kf import ScaleEKF

C_P0 = 10.0  # B5: prior std of the unknown offset c (ln units) when the first frame has no depth measurement


def meas_sigma(sigma_head, kappa: float, floor: float) -> float:
    """Std of an ln Z measurement: hypot(kappa * sigma_head, floor); NaN sigma_head -> NaN (measurement unusable)."""
    s = float(sigma_head) if sigma_head is not None else float("nan")
    if not math.isfinite(s) or s <= 0:
        return float("nan")
    return float(math.hypot(kappa * s, floor))


def r_of_rho(rho: float, alpha_dt: float) -> float:
    """r = (1 - exp(alpha_dt * rho)) / alpha_dt  (1/TTC under the project's MiD convention)."""
    return (1.0 - math.exp(alpha_dt * rho)) / alpha_dt


def _sa(p, z_hint):
    return min(max(p["sigma_a"] / max(z_hint, 1.0), p["sa_min"]), p["sa_max"])


def _q2(sa, T):
    return sa**2 * np.array([[T**4 / 4, T**3 / 2], [T**3 / 2, T**2]])


class DepthEKF:
    def __init__(self, p: dict):
        self.p = p
        self.x = self.P = self.t = None
        self.skips = self.age = 0

    def _init(self, t, y, s2):
        self.x = np.array([y, 0.0])
        self.P = np.diag([s2, self.p["sigma_r0"] ** 2])
        self.t, self.skips, self.age = t, 0, 1

    def step(
        self, t: float, logz: float, sigma: float, z_hint: float | None = None
    ) -> dict:
        """Feed ln Z (measurement) with std `sigma` at time t. z_hint (m) only scales the process noise (default exp(state))."""
        ok = (
            logz is not None
            and sigma is not None
            and math.isfinite(logz)
            and math.isfinite(sigma)
            and sigma > 0
        )
        if self.x is None:
            if not ok:
                return self._out("none")
            self._init(t, logz, sigma**2)
            return self._out("init")
        T = t - self.t
        if T <= 0:
            return self._out("none" if self.x is None else "stale")
        if T > self.p["max_gap_s"]:
            if not ok:
                self.x = self.P = None
                return self._out("none")
            self._init(t, logz, sigma**2)
            return self._out("init")
        z = z_hint if z_hint and math.isfinite(z_hint) else math.exp(self.x[0])
        F = np.array([[1.0, T], [0.0, 1.0]])
        xp = F @ self.x
        Pp = F @ self.P @ F.T + _q2(_sa(self.p, z), T)
        self.t = t
        if not ok:
            self.x, self.P = xp, Pp
            self.age += 1
            return self._out("missing")
        nu, S = logz - xp[0], Pp[0, 0] + sigma**2
        if abs(nu) > math.log(self.p["max_jump"]):
            self._init(t, logz, sigma**2)
            return self._out("reinit_jump")
        if nu * nu / S > self.p["gate_nis"]:
            self.x, self.P = xp, Pp
            self.skips += 1
            if self.skips > self.p["max_skips"]:
                self._init(t, logz, sigma**2)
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
        if self.x is None:
            return dict(
                r=float("nan"),
                rho=float("nan"),
                sigma_rho=float("nan"),
                ttc=float("nan"),
                alpha=float("nan"),
                age=0,
                status=status,
            )
        rho = float(self.x[1])
        a = self.p.get("alpha_dt", 0.1)
        return dict(
            r=r_of_rho(rho, a),
            rho=rho,
            sigma_rho=float(math.sqrt(max(self.P[1, 1], 0.0))),
            ttc=(-1.0 / rho) if rho < -1e-9 else float("inf"),
            alpha=math.exp(a * rho),
            age=self.age,
            status=status,
        )


class HybridEKF(ScaleEKF):
    """ScaleEKF [l, r] + nuisance offset c (ln Z = c - l); two measurements per frame: box scale (as EKF-h) and ln Z of FUc+R."""

    def __init__(self, p: dict):
        super().__init__(p, linear=False)
        # state is x3 = [l, r, c]; self.x / self.P (the [l, r] block) are kept in sync for _out()
        self.x3 = self.P3 = None

    def _init3(self, t, m, logz, sz):
        """x3 = [l, r, c]. With a depth measurement c0 = l0 + ln Z (var P_ll + sz^2, cov(l, c) = P_ll); without one c is vague."""
        self._init(t, m)
        P = np.zeros((3, 3))
        P[:2, :2] = self.P
        if logz is not None and sz is not None:
            c0 = m + logz
            P[2, 2] = sz**2 + self.P[0, 0]
            P[0, 2] = P[2, 0] = self.P[0, 0]
        else:
            c0, P[2, 2] = m, C_P0**2
        self.x3 = np.array([m, 0.0, c0])
        self.P3 = P

    def step(
        self,
        t: float,
        w: float,
        h: float,
        z_hint: float,
        height_only: bool,
        logz: float | None = None,
        sigma_z: float | None = None,
    ) -> dict:
        se = self.p["sigma_e"]
        if height_only or w <= 1:
            m, R = math.log(h), 2 * se**2 / h**2
        else:
            m, R = 0.5 * (math.log(w) + math.log(h)), se**2 * (1 / w**2 + 1 / h**2) / 2
        zok = (
            logz is not None
            and sigma_z is not None
            and math.isfinite(logz)
            and math.isfinite(sigma_z)
            and sigma_z > 0
        )
        lz, sz = (float(logz), float(sigma_z)) if zok else (None, None)
        if self.x3 is None or (t - self.t) > self.p["max_gap_s"]:
            self._init3(t, m, lz, sz)
            return self._out("init")
        T = t - self.t
        l, r, c = self.x3
        rT = min(r * T, self.p["max_rT"])
        xp = np.array([l - math.log(1 - rT), r / (1 - rT), c])
        F = np.eye(3)
        F[:2, :2] = np.array([[1.0, T / (1 - rT)], [0.0, 1 / (1 - rT) ** 2]])
        Q = np.zeros((3, 3))
        Q[:2, :2] = _q2(_sa(self.p, z_hint), T)
        Pp = F @ self.P3 @ F.T + Q
        self.t = t
        nu = m - xp[0]
        S = Pp[0, 0] + R
        if abs(nu) > math.log(self.p["max_jump"]):
            self._init3(t, m, lz, sz)
            return self._out("reinit_jump")
        if nu * nu / S > self.p["gate_nis"]:
            self.x3, self.P3 = xp, Pp
            self.skips += 1
            if self.skips > self.p["max_skips"]:
                self._init3(t, m, lz, sz)
                return self._out("reinit_skips")
            self.age += 1
            return self._out("gated")
        K = Pp[:, 0] / S
        x = xp + K * nu
        P = Pp - np.outer(K, Pp[0, :])
        status = "update"
        if zok:  # second measurement: ln Z = c - l
            Hz = np.array([-1.0, 0.0, 1.0])
            nz = lz - Hz @ x
            Sz = Hz @ P @ Hz + sz**2
            if nz * nz / Sz <= self.p["gate_nis"]:
                Kz = P @ Hz / Sz
                x = x + Kz * nz
                P = P - np.outer(Kz, Hz @ P)
            else:
                status = "update_zgated"
        self.x3, self.P3 = x, P
        self.skips = 0
        self.age += 1
        return self._out(status)

    def _out(self, status):
        if self.x3 is not None:
            self.x, self.P = self.x3[:2].copy(), self.P3[:2, :2].copy()
        return super()._out(status)
