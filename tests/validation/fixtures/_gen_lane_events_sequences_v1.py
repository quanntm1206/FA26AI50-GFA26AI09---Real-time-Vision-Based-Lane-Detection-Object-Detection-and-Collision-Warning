"""Generate lane_events_sequences_v1.json from the Python reference engine.

Run: PYTHONPATH=src python tests/validation/fixtures/_gen_lane_events_sequences_v1.py
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from adas_baselines.app.lane_events import LaneEventEngine, _project_to_ground, fit_boundary
from adas_baselines.lane.intrusion import CameraProfile, _rotation_matrix

DT_NS = int(100e6)  # 10 Hz
OUT = Path(__file__).with_name("lane_events_sequences_v1.json")


def _profile_dict() -> dict:
    return {
        "camera_id": "fixture_pinhole_v1",
        "image_width": 1280,
        "image_height": 720,
        "fx": 800.0,
        "fy": 800.0,
        "cx": 640.0,
        "cy": 360.0,
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
        "camera_height_m": 1.5,
        "camera_pitch_deg": 0.0,
        "camera_yaw_deg": 0.0,
        "camera_roll_deg": 0.0,
        "camera_offset_from_vehicle_center_m": 0.0,
        "calibration_method": "test_synthetic",
        "calibration_error": 0.0,
    }


def _make_profile() -> CameraProfile:
    d = _profile_dict()
    d["distortion_coefficients"] = tuple(d["distortion_coefficients"])
    return CameraProfile(**d)


def _ground_to_uv(X: float, Y: float, profile: CameraProfile) -> tuple[float, float]:
    R = np.asarray(_rotation_matrix(profile), dtype=np.float64)
    veh = np.array([
        X - profile.camera_offset_from_vehicle_center_m,
        Y,
        -profile.camera_height_m,
    ], dtype=np.float64)
    cam = R.T @ veh
    cam = cam / cam[0]
    u = profile.cx - profile.fx * cam[1]
    v = profile.cy - profile.fy * cam[2]
    return float(u), float(v)


def _polyline_at_y(y_m: float, profile: CameraProfile, n: int = 20) -> list[list[float]]:
    pts: list[list[float]] = []
    for X in np.linspace(4.5, 14.5, n):
        u, v = _ground_to_uv(float(X), float(y_m), profile)
        pts.append([u, v])
    return pts


@dataclass
class _Mark:
    type: str | None
    multiplicity: str | None
    color: str | None = "white"


def _run_sequence(
    name: str,
    description: str,
    frames_spec: list[dict],
    profile: CameraProfile,
) -> dict:
    eng = LaneEventEngine(profile)
    out_frames: list[dict] = []
    for spec in frames_spec:
        t_ns = int(spec["t_ns"])
        ys = spec["lane_ys"]  # list[float | None] — None = omit lane this frame
        lanes = []
        idx_map: list[int | None] = []  # original slot → compacted lane index
        for y in ys:
            if y is None:
                idx_map.append(None)
                continue
            idx_map.append(len(lanes))
            lanes.append({"pts": np.asarray(_polyline_at_y(float(y), profile), dtype=np.float64)})

        def _map_idx(raw: int | None) -> int:
            if raw is None or raw < 0:
                return -1
            mapped = idx_map[raw]
            return mapped if mapped is not None else -1

        ego_l = _map_idx(spec.get("ego_left"))
        ego_r = _map_idx(spec.get("ego_right"))
        mk_l = spec.get("marking_left")
        mk_r = spec.get("marking_right")
        ml = _Mark(**mk_l) if isinstance(mk_l, dict) else None
        mr = _Mark(**mk_r) if isinstance(mk_r, dict) else None
        fe = eng.update(t_ns, lanes, ego_l, ego_r, ml, mr)

        # Serialize lanes as image-space polylines (lists)
        lane_json = [{"pts": _polyline_at_y(float(y), profile)} for y in ys if y is not None]
        out_frames.append({
            "t_ns": t_ns,
            "lanes": lane_json,
            "ego_left_idx": ego_l,
            "ego_right_idx": ego_r,
            "marking_left": mk_l,
            "marking_right": mk_r,
            "expected": {
                "left": fe.left.to_dict(),
                "right": fe.right.to_dict(),
                "position_state": fe.position_state,
                "events": [e.to_dict() for e in fe.events],
            },
        })
    return {"name": name, "description": description, "frames": out_frames}


def _mk_broken():
    return {"type": "broken", "multiplicity": "single", "color": "white"}


def _mk_solid():
    return {"type": "solid", "multiplicity": "single", "color": "white"}


def build() -> dict:
    profile = _make_profile()
    sequences: list[dict] = []

    # 1) straight driving
    frames = []
    for i in range(15):
        frames.append({
            "t_ns": i * DT_NS,
            "lane_ys": [1.8, -1.8],
            "ego_left": 0,
            "ego_right": 1,
            "marking_left": _mk_broken(),
            "marking_right": _mk_broken(),
        })
    sequences.append(_run_sequence(
        "straight",
        "Constant ego boundaries; no lane-change events.",
        frames,
        profile,
    ))

    # 2) lane change left over broken line
    # Vehicle moves left: boundary A y: 1.8 → -1.8 over frames 5..15
    frames = []
    for i in range(25):
        if i < 5:
            ya = 1.8
        elif i <= 15:
            ya = 1.8 - 3.6 * (i - 5) / 10.0
        else:
            ya = -1.8
        yb = ya - 3.6  # right boundary stays one lane width to the right of A in road frame
        # Actually as vehicle moves left, both shift: start A=1.8 B=-1.8; end A=-1.8 B=-5.4
        if i < 5:
            yb = -1.8
        elif i <= 15:
            s = 3.6 * (i - 5) / 10.0
            ya = 1.8 - s
            yb = -1.8 - s
        else:
            ya, yb = -1.8, -5.4
        frames.append({
            "t_ns": i * DT_NS,
            "lane_ys": [ya, yb],
            "ego_left": 0,
            "ego_right": 1,
            "marking_left": _mk_broken(),
            "marking_right": _mk_broken(),
        })
    sequences.append(_run_sequence(
        "lane_change_left_broken",
        "Cross left boundary (+→−) over broken marking → LANE_CHANGE_LEFT.",
        frames,
        profile,
    ))

    # 3) lane change right over solid line
    frames = []
    for i in range(25):
        if i < 5:
            yl, yr = 1.8, -1.8
        elif i <= 15:
            s = 3.6 * (i - 5) / 10.0
            yl, yr = 1.8 + s, -1.8 + s  # vehicle moves right → ys increase
        else:
            yl, yr = 5.4, 1.8
        frames.append({
            "t_ns": i * DT_NS,
            "lane_ys": [yl, yr],
            "ego_left": 0,
            "ego_right": 1,
            "marking_left": _mk_solid(),
            "marking_right": _mk_solid(),
        })
    sequences.append(_run_sequence(
        "lane_change_right_solid",
        "Cross right boundary (−→+) over solid marking → VIOLATION_SOLID_RIGHT.",
        frames,
        profile,
    ))

    # 4) 0.3 s flicker across the line (no event)
    frames = []
    for i in range(20):
        if 5 <= i <= 7:  # 3 frames = 0.3 s at opposite sign
            ya = -0.2
        else:
            ya = 1.8
        frames.append({
            "t_ns": i * DT_NS,
            "lane_ys": [ya, -1.8],
            "ego_left": 0,
            "ego_right": 1,
            "marking_left": _mk_broken(),
            "marking_right": _mk_broken(),
        })
    sequences.append(_run_sequence(
        "flicker_0_3s",
        "Sign flip lasting 0.3 s then restore; must not emit.",
        frames,
        profile,
    ))

    # 5) lane loss 0.3 s mid change (track kept)
    # Slow cross so after a 0.3 s dropout the |Δy| stays within the 1.0 m gate.
    # ya timeline (10 Hz): hold 1.2 → step toward −0.9; first negative at i=8;
    # drop i=9..11; resume i=12 with ya still within 1 m of last seen.
    ya_series = {
        0: 1.2, 1: 1.2, 2: 1.2, 3: 1.2, 4: 1.2, 5: 1.2,
        6: 0.6, 7: 0.25, 8: -0.15,  # cand_start at i=8
        # 9..11 dropped
        12: -0.55, 13: -0.7, 14: -0.85, 15: -0.95, 16: -1.0,
        17: -1.0, 18: -1.0, 19: -1.0, 20: -1.0, 21: -1.0, 22: -1.0, 23: -1.0, 24: -1.0,
    }
    frames = []
    for i in range(25):
        yb = -2.0
        if 9 <= i <= 11:
            frames.append({
                "t_ns": i * DT_NS,
                "lane_ys": [None, yb],
                "ego_left": -1,
                "ego_right": 1,
                "marking_left": None,
                "marking_right": _mk_broken(),
            })
        else:
            frames.append({
                "t_ns": i * DT_NS,
                "lane_ys": [ya_series[i], yb],
                "ego_left": 0,
                "ego_right": 1,
                "marking_left": _mk_broken(),
                "marking_right": _mk_broken(),
            })
    sequences.append(_run_sequence(
        "lane_loss_mid_change",
        "0.3 s dropout of the crossing boundary mid-change; track kept, event still fires.",
        frames,
        profile,
    ))

    # 6) 3 lanes with ego re-assignment after crossing
    frames = []
    for i in range(25):
        if i < 5:
            s = 0.0
        elif i <= 15:
            s = 3.6 * (i - 5) / 10.0
        else:
            s = 3.6
        # Road-fixed boundaries at +1.8, -1.8, -5.4 → vehicle frame
        y_left_road = 1.8 - s      # A (crossed when going left)
        y_mid_road = -1.8 - s      # B
        y_far_right = -5.4 - s     # C
        # Before crossing (A > 0): ego_left=A(0), ego_right=B(1)
        # After crossing (A < 0): ego_left=B(1) reassigned? Actually new ego lane uses
        # former A as right and a new left. With 3 lanes: after cross, ego_left=A? No —
        # after moving into the left lane, ego boundaries are the old left-of-left and A.
        # Simpler model with lanes [L_outer, A, B]:
        # Before: ego_left=A idx1, ego_right=B idx2; L_outer idx0
        # After A crosses to negative: ego_left=L_outer idx0, ego_right=A idx1
        y_outer = 5.4 - s
        lane_ys = [y_outer, y_left_road, y_mid_road]
        if y_left_road > 0:
            ego_l, ego_r = 1, 2
        else:
            ego_l, ego_r = 0, 1  # re-assignment: crossed boundary becomes ego-right
        frames.append({
            "t_ns": i * DT_NS,
            "lane_ys": lane_ys,
            "ego_left": ego_l,
            "ego_right": ego_r,
            "marking_left": _mk_broken(),
            "marking_right": _mk_broken(),
        })
    sequences.append(_run_sequence(
        "three_lanes_reassignment",
        "Three boundaries; after crossing, ego indices reassign but track continues.",
        frames,
        profile,
    ))

    return {
        "schema": "lane_events_sequences_v1",
        "camera_profile": _profile_dict(),
        "dt_ns": DT_NS,
        "sequences": sequences,
    }


def main() -> None:
    doc = build()
    # Sanity prints
    for seq in doc["sequences"]:
        evs = []
        for fr in seq["frames"]:
            for e in fr["expected"]["events"]:
                evs.append(e)
        print(f"{seq['name']}: frames={len(seq['frames'])} events={evs}")
    OUT.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
