"""Live GPS+IMU speed fusion wrapping SpeedKalman."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from adas_baselines.risk.speed_fusion import SpeedKalman, estimate_forward_axis

DEFAULT_PARAMS = Path(__file__).resolve().parents[3] / "configs" / "risk" / "fusion_params_live.json"
AXIS_MIN_ACCEL = 200


class LiveSpeed:
    """Online speed estimate from GPS fixes + IMU accel (optional forward-axis projection)."""

    def __init__(self, params_path: str | Path | None = None) -> None:
        path = Path(params_path) if params_path is not None else DEFAULT_PARAMS
        params = json.loads(path.read_text(encoding="utf-8"))
        self.q_acc = float(params["q_acc"])
        self.q_bias = float(params["q_bias"])
        self.r_gps_floor = float(params["r_gps_floor"])
        self.kf = SpeedKalman(q_acc=self.q_acc, q_bias=self.q_bias, r_gps=self.r_gps_floor**2)
        self._last_t_s: float | None = None
        self._last_a: float = 0.0
        self._last_gps_v: float | None = None
        self._last_gps_sigma: float | None = None
        self._last_gps_t_s: float | None = None
        self._accel_t: list[float] = []
        self._accel_xyz: list[list[float]] = []
        self._gps_t: list[float] = []
        self._gps_v: list[float] = []
        self._axis: np.ndarray | None = None
        self._axis_ready = False

    def _r_gps(self, speed_acc_mps: float | None) -> float:
        acc = 0.0 if speed_acc_mps is None else float(speed_acc_mps)
        return max(acc, self.r_gps_floor) ** 2

    def _maybe_estimate_axis(self) -> None:
        if self._axis_ready or len(self._accel_t) < AXIS_MIN_ACCEL:
            return
        if len(self._gps_t) < 2:
            return
        est = estimate_forward_axis(self._accel_t, self._accel_xyz, self._gps_t, self._gps_v)
        axis = np.asarray(est["axis"], dtype=float)
        if float(np.linalg.norm(axis)) > 1e-9:
            self._axis = axis / np.linalg.norm(axis)
            self._axis_ready = True

    def on_gps(self, sample: dict) -> None:
        t_ns = int(sample["t_ns"])
        t_s = t_ns / 1e9
        v = float(sample["speed_mps"])
        sigma = sample.get("speed_acc_mps")
        r = self._r_gps(None if sigma is None else float(sigma))
        if self._last_t_s is not None and self.kf.speed() is not None and t_s > self._last_t_s:
            self.kf.predict(self._last_a, t_s - self._last_t_s)
        self.kf.update(v, r=r)
        self._last_t_s = t_s
        self._last_gps_v = v
        self._last_gps_sigma = None if sigma is None else float(sigma)
        self._last_gps_t_s = t_s
        self._gps_t.append(t_s)
        self._gps_v.append(v)
        self._maybe_estimate_axis()

    def on_imu(self, samples: list[dict]) -> None:
        for s in samples:
            if s.get("sensor") != "accel":
                continue
            t_ns = int(s["t_ns"])
            t_s = t_ns / 1e9
            xyz = [float(s["x"]), float(s["y"]), float(s["z"])]
            self._accel_t.append(t_s)
            self._accel_xyz.append(xyz)
            self._maybe_estimate_axis()
            if not self._axis_ready:
                continue
            a_meas = float(np.dot(np.asarray(xyz, dtype=float), self._axis))
            if self._last_t_s is not None and self.kf.speed() is not None and t_s > self._last_t_s:
                self.kf.predict(a_meas, t_s - self._last_t_s)
            self._last_t_s = t_s
            self._last_a = a_meas

    def speed(self, t_ns: int) -> tuple[float | None, float | None, str]:
        t_s = int(t_ns) / 1e9
        if self.kf.speed() is not None:
            if self._last_t_s is not None and t_s > self._last_t_s:
                self.kf.predict(self._last_a, t_s - self._last_t_s)
                self._last_t_s = t_s
            v = self.kf.speed()
            sigma = None
            if self.kf.P is not None:
                sigma = float(np.sqrt(max(float(self.kf.P[0, 0]), 0.0)))
            source = "fused" if self._axis_ready else "gps"
            return v, sigma, source
        if self._last_gps_v is not None:
            return self._last_gps_v, self._last_gps_sigma, "gps"
        return None, None, "none"
