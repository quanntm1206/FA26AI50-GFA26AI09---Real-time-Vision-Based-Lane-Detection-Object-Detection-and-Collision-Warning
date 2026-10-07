"""Fusion engine for the handoff runtime (parallel_perception --fusion-hook).

Per frame and track: size cue (similar triangles, vehicle-type prior, optional residual B) + ground-contact cue
(+ dense-depth cues, reported and optionally fused) -> fuse_range_cues -> per-track Kalman -> TTC -> lane relation
-> warning level, written as track_range_risk_v1 rows. Every abstention carries a reason code (fail-closed).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from adas_baselines.depth.geometric import (
    GeometricRangeFilter,
    RangeCue,
    estimate_ground_contact_range,
    fuse_range_cues,
)
from adas_baselines.depth.ttc import DistanceObservation, classify_warning, estimate_ttc
from adas_baselines.lane.intrusion import CameraProfile
from adas_baselines.lane.relation import TrackFootprint, classify_track_lane_relation

from geodepth.config import PROJECT_ROOT, load_yaml
from geodepth.depth.dense import box_depth_median
from geodepth.depth.residual import EDGE_PX
from geodepth.depth.size_prior import z_sigma
from geodepth.io import sha256_file

SCHEMA_CLASSES = ("person", "bicycle", "motorcycle", "car", "bus", "truck")
IN_PATH = {"SAME_LANE": True, "CUT_IN": True, "ADJACENT": False, "OUTSIDE_COVERAGE": False, "UNKNOWN": None}
NS = 1_000_000_000
# residual B was trained on KITTI Car/Van/Truck only (learnable_rows); never apply it to other classes
RESIDUAL_CLASSES = {"car", "truck"}
# runtime vehicle_type labels valid per detector class (size_prior_v1 'pickup' comes from the car head only)
TYPE_LABELS_FOR_CLASS = {"car": {"low", "tall", "pickup", "minibus_van"}, "truck": {"work_van", "heavy_truck"}}
TRUNCATED_SIGMA_FACTOR = 2.0  # box cut by the image border: visible height < true height -> range is an over-estimate


@dataclass
class HookConfig:
    stale_ms: float = 300.0
    box_core_frac: float = 0.5
    bbox_sigma_px: float = 2.0
    contact_point_sigma_px: float = 5.0
    dense_rel_sigma: float = 0.25
    fuse_dense: bool = False
    ttc_window: int = 10
    track_ttl_s: float = 1.0
    min_type_box_px: float = 48.0
    depth_model_id: str = "depth-anything-v2-metric-outdoor-small"
    depth_weights_sha256: str = "0" * 64


@dataclass
class _Track:
    filt: GeometricRangeFilter = field(default_factory=GeometricRangeFilter)
    history: list = field(default_factory=list)
    last_ts: int = -1


def temporal_update(st: _Track, measurement_m: float, sigma_m: float, ts: int):
    """Kalman update + history append. A non-positive / non-finite filtered range (fast closing extrapolated past the
    camera) cannot be a distance: reset the track's filter and history and return None (fail-closed)."""
    state = st.filt.update(measurement_m, timestamp_ns=ts, measurement_sigma_m=sigma_m)
    if not (math.isfinite(state.range_m) and state.range_m > 0 and math.isfinite(state.sigma_m) and state.sigma_m > 0):
        st.filt, st.history = GeometricRangeFilter(), []
        return None
    st.history.append(DistanceObservation(ts / NS, float(state.range_m)))
    return state


def camera_profile_from_json(path: str | Path) -> CameraProfile:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    names = {f.name for f in fields(CameraProfile)}
    kw = {k: doc[k] for k in names}
    kw["distortion_coefficients"] = tuple(kw["distortion_coefficients"])
    return CameraProfile(**kw), bool(doc.get("calibration_valid", True))


def _cue_json(cue: RangeCue | None, default_reason: str, prior: str | None = None) -> dict:
    if cue is None or not cue.valid:
        reasons = list(cue.reason_codes) if cue is not None and cue.reason_codes else [default_reason]
        out: dict[str, Any] = {"value_m": None, "sigma_m": None, "reason_codes": reasons}
    else:
        out = {
            "value_m": float(cue.longitudinal_m),
            "sigma_m": float(cue.sigma_m),
            "reason_codes": list(cue.reason_codes),
        }
    if prior is not None:
        out["prior"] = prior
    return out


def touches_edge(box, image_wh) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= EDGE_PX or y1 <= EDGE_PX or x2 >= image_wh[0] - EDGE_PX or y2 >= image_wh[1] - EDGE_PX


class DepthFrameWriter:
    """Writes each new depth map once (npy) plus a depth_frame_v1 line, for the DEP-01 submission."""

    def __init__(self, out_dir: Path, model_id: str, weights_sha256: str) -> None:
        self.dir = Path(out_dir)
        (self.dir / "maps").mkdir(parents=True, exist_ok=True)
        self.model_id, self.weights_sha256 = model_id, weights_sha256
        self.last_id, self.last_ts = None, -1

    def maybe_write(self, depth: dict | None, frame: dict, age_ms: float | None) -> None:
        if depth is None or depth.get("frame_id") is None or depth["frame_id"] == self.last_id:
            return
        ts = int(frame["timestamp_ns"] - (age_ms or 0.0) * 1e6)
        if ts <= self.last_ts:
            return
        self.last_id, self.last_ts = depth["frame_id"], ts
        arr = np.asarray(depth["map"], np.float32)
        path = self.dir / "maps" / f"{depth['frame_id']}.npy"
        np.save(path, arr)
        row = {
            "schema": "depth-frame-v1",
            "frame_id": str(depth["frame_id"]),
            "timestamp_ns": ts,
            "model": {
                "model_id": self.model_id,
                "weights_sha256": self.weights_sha256,
                "input_wh": [int(v) for v in depth["input_wh"]],
                "dtype": "float32",
            },
            "depth": {
                "path": f"depth/maps/{path.name}",
                "format": "npy",
                "width": int(arr.shape[1]),
                "height": int(arr.shape[0]),
                "sha256": sha256_file(path),
                "units": "m",
                "scale_type": "metric",
                "valid_ratio": float(np.mean(np.isfinite(arr) & (arr > 0))),
            },
            "timing_ms": {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0},
        }
        with (self.dir / "depth_frames.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row) + "\n")


class ResidualRuntime:
    """Method B at inference: rebuilds exported Laplace heads (ResidualCorrector.export); an export with "members"
    is a seed ensemble combined like depth.ensemble.Ensemble (geometric mean of ranges, mean sigma)."""

    def __init__(self, export: dict) -> None:
        import torch

        from geodepth.depth.residual import LaplaceHead

        self.heads = []
        for m in export.get("members", [export]):
            net = LaplaceHead(len(m["mu"]), m["hidden"])
            net.load_state_dict({k: torch.tensor(v) for k, v in m["state_dict"].items()})
            net.eval()
            self.heads.append(
                (m["features"], m.get("use_type_probs", True), np.asarray(m["mu"]), np.asarray(m["sd"]), net)
            )

    def correct(self, row: dict, z_a: float) -> tuple[float, float]:
        import torch

        from geodepth.depth.residual import residual_features

        logs, sigmas = [], []
        for mode, use_probs, mu, sd, net in self.heads:
            x = (residual_features(row, z_a, mode=mode, use_type_probs=use_probs) - mu) / sd
            with torch.no_grad():
                m, lb = net(torch.tensor(x[None], dtype=torch.float32))
            z = z_a * math.exp(float(m[0]))
            logs.append(math.log(z))
            sigmas.append(z * math.sqrt(2) * math.exp(float(lb[0])))
        return math.exp(sum(logs) / len(logs)), sum(sigmas) / len(sigmas)


class FusionEngine:
    def __init__(
        self,
        size_prior: dict,
        camera: CameraProfile,
        calibration_valid: bool,
        residual: ResidualRuntime | None,
        depth_writer: DepthFrameWriter | None,
        cfg: HookConfig,
    ) -> None:
        self.prior, self.camera, self.calibration_valid = size_prior, camera, calibration_valid
        self.residual, self.depth_writer, self.cfg = residual, depth_writer, cfg
        self.tracks: dict[str, _Track] = {}

    @classmethod
    def from_files(cls, *, size_prior, camera, residual=None, depth_out=None, cfg: HookConfig | None = None):
        cfg = cfg or HookConfig()
        prior = json.loads(Path(size_prior).read_text(encoding="utf-8"))
        profile, valid = camera_profile_from_json(camera)
        res = ResidualRuntime(json.loads(Path(residual).read_text(encoding="utf-8"))) if residual else None
        writer = DepthFrameWriter(Path(depth_out), cfg.depth_model_id, cfg.depth_weights_sha256) if depth_out else None
        return cls(prior, profile, valid, res, writer, cfg)

    @classmethod
    def from_env(cls):
        path = os.environ.get("GEODEPTH_HOOK_CONFIG", str(PROJECT_ROOT / "configs" / "integration" / "hook.yaml"))
        c = load_yaml(path)
        known = {f.name for f in fields(HookConfig)}
        cfg = HookConfig(**{k: v for k, v in c.items() if k in known})
        return cls.from_files(
            size_prior=c["size_prior"],
            camera=c["camera"],
            residual=c.get("residual") or None,
            depth_out=c.get("depth_out") or None,
            cfg=cfg,
        )

    # ---- cues -------------------------------------------------------------------------------------------------
    def _height_prior(self, det: dict, image_wh) -> tuple[float, float, str, dict]:
        cls_entry = self.prior["classes"][det["broad_class"]]
        vt = det.get("vehicle_type") or {}
        box_h = det["bbox_xyxy_px"][3] - det["bbox_xyxy_px"][1]
        label, conf = vt.get("label"), vt.get("confidence")
        usable = (label in TYPE_LABELS_FOR_CLASS.get(det["broad_class"], set())
                  and label in self.prior.get("vehicle_types", {})
                  and isinstance(conf, (int, float)) and math.isfinite(conf) and 0.0 <= conf <= 1.0
                  and box_h >= self.cfg.min_type_box_px and not touches_edge(det["bbox_xyxy_px"], image_wh))
        if usable:
            t, w = self.prior["vehicle_types"][label], float(conf)
            mu = w * t["height_m"] + (1 - w) * cls_entry["height_m"]
            second = w * (t["sigma_m"] ** 2 + t["height_m"] ** 2) + (1 - w) * (
                cls_entry["sigma_m"] ** 2 + cls_entry["height_m"] ** 2
            )
            return mu, math.sqrt(max(second - mu * mu, 1e-12)), f"vehicle_types.{label}", t
        return cls_entry["height_m"], cls_entry["sigma_m"], f"classes.{det['broad_class']}", cls_entry

    def _row_for_residual(self, det: dict, image_wh) -> dict:
        x1, y1, x2, y2 = det["bbox_xyxy_px"]
        vt = det.get("vehicle_type")
        probs = None
        if vt and det["broad_class"] == "car":
            labels = ["low", "minibus_van", "pickup", "tall"]
            conf = float(vt["confidence"])
            rest = (1.0 - conf) / (len(labels) - 1)
            probs = {k: (conf if k == vt["label"] else rest) for k in labels}
        return {
            "bbox_xyxy": [x1, y1, x2, y2],
            "box_h": y2 - y1,
            "box_w": x2 - x1,
            "img_w": image_wh[0],
            "img_h": image_wh[1],
            "fx": self.camera.fx,
            "fy": self.camera.fy,
            "cx": self.camera.cx,
            "cy": self.camera.cy,
            "head": "car" if det["broad_class"] == "car" else None,
            "type_probs": probs,
        }

    def _size_cue(self, det: dict, image_wh, ts: int) -> tuple[RangeCue, str, dict]:
        h_m, sd_m, key, entry = self._height_prior(det, image_wh)
        box_h = det["bbox_xyxy_px"][3] - det["bbox_xyxy_px"][1]
        if box_h <= 1:
            return RangeCue.invalid("size", "BOX_TOO_SMALL", timestamp_ns=ts), key, entry
        z, s = z_sigma(self.camera.fy, h_m, sd_m, box_h, self.cfg.bbox_sigma_px)
        reasons: tuple[str, ...] = ()
        if touches_edge(det["bbox_xyxy_px"], image_wh):
            s *= TRUNCATED_SIGMA_FACTOR
            reasons = ("SIZE_BOX_TRUNCATED",)
        elif self.residual is not None and det["broad_class"] in RESIDUAL_CLASSES:
            z, s = self.residual.correct(self._row_for_residual(det, image_wh), z)
        if not (math.isfinite(z) and z > 0 and math.isfinite(s) and s > 0):
            return RangeCue.invalid("size", "SIZE_NONFINITE", timestamp_ns=ts), key, entry
        return RangeCue("size", z, max(s, 1e-6), timestamp_ns=ts, reason_codes=reasons), key, entry

    def _ground_cue(self, det: dict, image_wh, ts: int) -> RangeCue:
        if not self.calibration_valid:
            return RangeCue.invalid("ground_plane", "CALIBRATION_INVALID", timestamp_ns=ts)
        if touches_edge(det["bbox_xyxy_px"], image_wh):
            return RangeCue.invalid("ground_plane", "BOX_TOUCHES_IMAGE_EDGE", timestamp_ns=ts)
        cp = det.get("contact_point_px")
        if not cp:
            return RangeCue.invalid("ground_plane", "NO_CONTACT_POINT", timestamp_ns=ts)
        return estimate_ground_contact_range(
            contact_point_px=tuple(cp),
            camera_profile=self.camera,
            contact_point_sigma_px=self.cfg.contact_point_sigma_px,
            timestamp_ns=ts,
        )

    def _depth_cue(self, det, depth, image_wh, age_ms, core_frac, ts) -> RangeCue:
        if depth is None or age_ms is None:
            return RangeCue.invalid("depth", "NO_DEPTH", timestamp_ns=ts)
        if age_ms > self.cfg.stale_ms:
            return RangeCue.invalid("depth", "DEPTH_STALE", timestamp_ns=ts)
        z = box_depth_median(np.asarray(depth["map"]), det["bbox_xyxy_px"], image_wh, core_frac)
        if not math.isfinite(z) or z <= 0:
            return RangeCue.invalid("depth", "DEPTH_NO_VALID_PIXELS", timestamp_ns=ts)
        return RangeCue("depth", z, z * self.cfg.dense_rel_sigma, timestamp_ns=ts)

    # ---- per-track temporal / lane / risk ---------------------------------------------------------------------
    def _lane_relation(self, tid, rng, sigma, lateral, half_width, lane_row, lane_ground, lane_age, ts):
        model_id = ((lane_row or {}).get("model") or {}).get("model_id")
        if rng is None:
            return {
                "relation": "UNKNOWN",
                "lane_model_id": model_id,
                "lane_age_ms": lane_age,
                "reason_codes": ["NO_RANGE"],
            }
        if not lane_ground or not lane_ground.get("valid") or lane_age is None or lane_age > self.cfg.stale_ms:
            return {
                "relation": "UNKNOWN",
                "lane_model_id": model_id,
                "lane_age_ms": lane_age,
                "reason_codes": ["LANE_INVALID_OR_STALE"],
            }
        rel = classify_track_lane_relation(
            track=TrackFootprint(tid, rng, lateral, half_width, 0.0, sigma, ts),
            left_boundary_ground_points_m=lane_ground["left_boundary_ground_points_m"],
            right_boundary_ground_points_m=lane_ground["right_boundary_ground_points_m"],
            lane_timestamp_ns=int(ts - lane_age * 1e6),
            range_timestamp_ns=ts,
            now_ns=ts,
            calibration_valid=self.calibration_valid,
            stale_after_ms=self.cfg.stale_ms,
        )
        return {
            "relation": rel.relation,
            "lane_model_id": model_id,
            "lane_age_ms": lane_age,
            "reason_codes": list(rel.reason_codes) or ["OK"],
        }

    def __call__(self, frame, track_row, lane_row, lane_ground, depth, ages_ms) -> list[dict]:
        ts = int(frame["timestamp_ns"])
        image_wh = frame.get("image_wh") or track_row.get("image_wh")
        depth_age = (ages_ms or {}).get("depth")
        lane_age = (ages_ms or {}).get("lane")
        if self.depth_writer is not None:
            self.depth_writer.maybe_write(depth, frame, depth_age)
        self.tracks = {k: v for k, v in self.tracks.items() if ts - v.last_ts <= self.cfg.track_ttl_s * NS}
        rows = []
        for det in track_row.get("detections", []):
            if det.get("broad_class") not in SCHEMA_CLASSES or det.get("track_id") is None:
                continue
            tid = str(det["track_id"])
            x1, y1, x2, y2 = det["bbox_xyxy_px"]
            if x2 - x1 <= 1 or y2 - y1 <= 1:
                rows.append(self._abstain_row(tid, det, frame, ts, depth_age, "DEGENERATE_BOX"))
                continue
            try:
                rows.append(self._track_row(tid, det, image_wh, depth, depth_age, lane_row, lane_ground, lane_age, frame, ts))
            except Exception as exc:  # noqa: BLE001  one bad detection must not drop the other tracks of the frame
                self.tracks.pop(tid, None)
                rows.append(self._abstain_row(tid, det, frame, ts, depth_age, f"INTERNAL_ERROR_{type(exc).__name__}"))
        return rows

    @staticmethod
    def _abstain_row(tid, det, frame, ts, depth_age, reason) -> dict:
        null = {"value_m": None, "sigma_m": None, "reason_codes": [reason]}
        return {
            "schema": "track-range-risk-v1", "frame_id": frame["frame_id"], "timestamp_ns": ts, "track_id": tid,
            "broad_class": det["broad_class"], "depth_age_ms": depth_age,
            "cues": {k: dict(null) for k in ("mask_median", "box_core_median", "box_full_median", "size", "ground_contact")},
            "fused": {"range_longitudinal_m": None, "range_sigma_m": None, "range_lateral_m": None, "valid_cues": [],
                      "stale": False, "reason_codes": [reason]},
            "temporal": {"range_m": None, "range_rate_mps": None, "sigma_m": None},
            "ttc": {"ttc_seconds": None, "relative_speed_mps": None, "method": "linear_regression", "history_len": 0,
                    "reason": reason},
            "lane_relation": {"relation": "UNKNOWN", "lane_model_id": None, "lane_age_ms": None, "reason_codes": [reason]},
            "risk": {"level": "safe", "in_ego_path": None, "presentation": "OFF", "reason_codes": [reason]},
        }

    def _track_row(self, tid, det, image_wh, depth, depth_age, lane_row, lane_ground, lane_age, frame, ts) -> dict:
        reasons: list[str] = []
        st = self.tracks.get(tid)
        if st is None or ts <= st.last_ts:
            if st is not None:
                reasons.append("TRACK_RESET")
            st = self.tracks[tid] = _Track()
        st.last_ts = ts

        size, prior_key, entry = self._size_cue(det, image_wh, ts)
        ground = self._ground_cue(det, image_wh, ts)
        core = self._depth_cue(det, depth, image_wh, depth_age, self.cfg.box_core_frac, ts)
        full = self._depth_cue(det, depth, image_wh, depth_age, 1.0, ts)
        to_fuse = [size, ground] + (
            [RangeCue("depth", core.longitudinal_m, core.sigma_m, timestamp_ns=ts)]
            if self.cfg.fuse_dense and core.valid
            else []
        )
        fused = fuse_range_cues(track_id=tid, cues=to_fuse, timestamp_ns=ts, max_age_ns=int(self.cfg.stale_ms * 1e6))
        names = {"size": "size", "ground_plane": "ground_contact", "depth": "box_core_median"}
        valid_cues = [names[s] for s in fused.valid_cues if s in names]
        reasons += list(fused.reason_codes)

        temporal = {"range_m": None, "range_rate_mps": None, "sigma_m": None}
        ttc = {
            "ttc_seconds": None,
            "relative_speed_mps": None,
            "method": "linear_regression",
            "history_len": len(st.history),
            "reason": "no_range",
        }
        rng = sig = None
        state = None
        if fused.range_longitudinal_m is not None:
            state = temporal_update(st, fused.range_longitudinal_m, fused.range_sigma_m, ts)
            if state is None:
                reasons.append("TEMPORAL_RANGE_NONPOSITIVE_RESET")
                ttc["reason"] = "temporal_reset"
        if state is not None:
            rng, sig = float(state.range_m), float(state.sigma_m)
            temporal = {"range_m": rng, "range_rate_mps": float(state.relative_range_rate_mps), "sigma_m": sig}
            st.history = st.history[-self.cfg.ttc_window :]
            ttc["history_len"] = len(st.history)
            if len(st.history) >= 2:
                est = estimate_ttc(st.history, method="linear_regression")
                ttc.update(
                    {
                        "ttc_seconds": est.ttc_seconds,
                        "relative_speed_mps": float(est.relative_speed_mps),
                        "reason": est.reason,
                    }
                )
            else:
                ttc["reason"] = "insufficient_history"

        x1, _, x2, _ = det["bbox_xyxy_px"]
        lateral = fused.range_lateral_m
        if lateral is None and rng is not None:
            lateral = -(((x1 + x2) / 2) - self.camera.cx) / self.camera.fx * rng
        lane = self._lane_relation(
            tid,
            rng,
            sig,
            lateral if lateral is not None else 0.0,
            entry.get("width_m", 1.8) / 2,
            lane_row,
            lane_ground,
            lane_age,
            ts,
        )
        in_path = IN_PATH[lane["relation"]]
        level, risk_reasons = "safe", []
        if in_path is True and rng is not None:
            level = classify_warning(distance_m=rng, ttc_seconds=ttc["ttc_seconds"], in_ego_path=True)
            risk_reasons.append("IN_EGO_PATH")
        else:
            risk_reasons.append("NOT_IN_EGO_PATH" if in_path is False else "EGO_PATH_UNKNOWN")

        return {
            "schema": "track-range-risk-v1",
            "frame_id": frame["frame_id"],
            "timestamp_ns": ts,
            "track_id": tid,
            "broad_class": det["broad_class"],
            "depth_age_ms": depth_age,
            "cues": {
                "mask_median": {"value_m": None, "sigma_m": None, "reason_codes": ["NO_MASK"]},
                "box_core_median": _cue_json(core, "NO_DEPTH"),
                "box_full_median": _cue_json(full, "NO_DEPTH"),
                "size": _cue_json(size, "SIZE_UNAVAILABLE", prior=prior_key),
                "ground_contact": _cue_json(ground, "GROUND_UNAVAILABLE"),
            },
            "fused": {
                "range_longitudinal_m": fused.range_longitudinal_m,
                "range_sigma_m": fused.range_sigma_m,
                "range_lateral_m": lateral if rng is not None else None,
                "valid_cues": valid_cues,
                "stale": bool(fused.stale),
                "reason_codes": reasons or (["NO_VALID_RANGE_CUE"] if rng is None else []),
            },
            "temporal": temporal,
            "ttc": ttc,
            "lane_relation": lane,
            "risk": {"level": level, "in_ego_path": in_path, "presentation": "OFF", "reason_codes": risk_reasons},
        }


_ENGINE: FusionEngine | None = None


def hook(frame, track_row, lane_row, lane_ground, depth, ages_ms):
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = FusionEngine.from_env()
    return _ENGINE(frame, track_row, lane_row, lane_ground, depth, ages_ms)
