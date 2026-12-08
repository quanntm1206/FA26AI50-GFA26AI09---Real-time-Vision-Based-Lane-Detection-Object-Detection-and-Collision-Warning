"""v10: multi-cue EKF for object TTC. Same state, transition, gate and re-init rules as ScaleEKF (v8, box height),
plus scalar measurements of the log motion-in-depth of a frame pair (t - k, t) from an image cue
(OX-M Siamese crop net, or a dense optical-expansion map pooled in the box).

With r = 1/TTC at time t and constant closing speed v = r * Z_t:  Z_{t-k} = Z_t (1 + k dt r), so
    log tau_k = log(Z_t / Z_{t-k}) = -ln(1 + k dt r),   d/dr = -k dt / (1 + k dt r).
(The papers write the forward pair: tau = Z_1/Z_0 = 1 - dt/TTC_0 -> TTC_0 = dt / (1 - tau); same physics.)
Each cue carries its own std; cues are applied after the box update, each behind its own NIS gate. On the first frame of a
track (box init) a cue already updates r, so the image cue shortens the warm-up that LS-5 / EKF-h need."""

import math

import numpy as np

from .ttc_kf import ScaleEKF


def logtau_of_r(r, k, dt):
    return -math.log1p(k * dt * r)


def r_of_logtau(lt, k, dt):
    """Inverse TTC at the later frame from one pair (t-k, t)."""
    return (math.exp(-lt) - 1.0) / (k * dt)


class MultiCueEKF(ScaleEKF):
    def __init__(self, p: dict, cue_gate: float = 9.0):
        super().__init__(p)
        self.cue_gate = cue_gate
        self.n_cue_used = 0
        self.n_cue_gated = 0

    def step(self, t, w, h, z_hint, height_only, cues=()):
        """cues: iterable of (k, logtau, sigma, dt) for pairs ending at this frame. Returns ScaleEKF.step output + cue counts."""
        o = super().step(t, w, h, z_hint, height_only)
        used = 0
        for k, lt, sd, dt in cues:
            if (
                lt is None
                or sd is None
                or not np.isfinite(lt)
                or not np.isfinite(sd)
                or sd <= 0
            ):
                continue
            r = float(self.x[1])
            if (
                1 + k * dt * r <= 0.05
            ):  # outside the model's domain (TTC shorter than the pair gap)
                continue
            Hr = -k * dt / (1 + k * dt * r)
            nu = lt - logtau_of_r(r, k, dt)
            S = Hr * Hr * self.P[1, 1] + sd * sd
            if nu * nu / S > self.cue_gate:
                self.n_cue_gated += 1
                continue
            K = self.P[:, 1] * Hr / S
            self.x = self.x + K * nu
            self.P = self.P - np.outer(K, Hr * self.P[1, :])
            used += 1
        self.n_cue_used += used
        out = self._out(o["status"])
        out["n_cues"] = used
        return out
