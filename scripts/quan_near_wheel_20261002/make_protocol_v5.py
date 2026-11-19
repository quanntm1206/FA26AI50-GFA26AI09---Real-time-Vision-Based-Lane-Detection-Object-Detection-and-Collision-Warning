"""Lock protocol v5 = INNER near-wheel label cameras (v4 outer front_low_out cannot see the stripe once it is inside the wheel). Derived from v4 script: (v3 failed the static projection gate: outside_road_1m out of frame): low side/side-diagonal near-wheel mounts aimed (by geometry only) at the front-right wheel contact.

v2 mounts (all top-down/outward) failed the locked visual gate because the tyre itself hides the contact centre from
above (visual_gate_v1.json). v3 keeps poses, vehicle, frame size, caps and Town04-only rule from v2; only `mounts`
change. Aim = yaw/pitch pointing from the camera to front_wheel_contact (1.25, 0.715, 0). No rendered pixel was used.
Writes protocol_v3.json and static_projection_v3.json (pinhole projection, CARLA/UE axes: x fwd, y right, z up).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = Path(r"E:/FA26AI71_Quan/artifacts/lane/intrusion_next/bj_near_wheel_runtime_view_preflight_20261001/protocol_v2.json")
CAMS = {  # name: (x, y, z) in vehicle frame; front bumper of vehicle.audi.a2 is ~1.85 m ahead of the origin
    "front_low_in_a": (2.20, 0.30, 0.25),
    "front_low_in_b": (2.40, 0.10, 0.30),
    "front_low_in_c": (2.20, 0.50, 0.20),
}
FOV = 90


def aim(cam, target):
    dx, dy, dz = (t - c for t, c in zip(target, cam))
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    return pitch, yaw


def axes(pitch, yaw, roll=0.0):
    p, y, r = (math.radians(v) for v in (pitch, yaw, roll))
    cp, sp, cy, sy, cr, sr = math.cos(p), math.sin(p), math.cos(y), math.sin(y), math.cos(r), math.sin(r)
    fwd = (cp * cy, cp * sy, sp)
    right = (cy * sp * sr - sy * cr, sy * sp * sr + cy * cr, -cp * sr)
    up = (-cy * sp * cr - sy * sr, -sy * sp * cr + cy * sr, cp * cr)
    return fwd, right, up


def project(cam, pitch, yaw, point, w, h):
    d = [pt - c for pt, c in zip(point, cam)]
    fwd, right, up = axes(pitch, yaw)
    x = sum(a * b for a, b in zip(d, fwd)); yy = sum(a * b for a, b in zip(d, right)); z = sum(a * b for a, b in zip(d, up))
    if x <= 0:
        return None, x
    f = w / (2 * math.tan(math.radians(FOV) / 2))
    return [w / 2 + f * yy / x, h / 2 - f * z / x], x


def main() -> None:
    out_p = HERE / "protocol_v5.json"
    if out_p.exists():
        raise SystemExit("protocol_v5 already locked")
    proto = json.loads(V2.read_text(encoding="utf-8"))
    w, h = proto["frame_size"]
    proto["landmarks"]["inside_road_1m"] = [1.25, -0.285, 0]  # declared before projection/render
    c, o = proto["landmarks"]["front_wheel_contact"], proto["landmarks"]["inside_road_1m"]
    target = [(a + b) / 2 for a, b in zip(c, o)]  # aim between contact and outside paint so both stay in view
    mounts, rows = {}, []
    for name, cam in CAMS.items():
        pitch, yaw = aim(cam, target)
        mounts[name] = {"x": cam[0], "y": cam[1], "z": cam[2], "pitch": round(pitch, 2), "yaw": round(yaw, 2), "fov": FOV}
        lms = {}
        for lm, pt in proto["landmarks"].items():
            px, depth = project(cam, mounts[name]["pitch"], mounts[name]["yaw"], pt, w, h)
            lms[lm] = {"pixel_xy": px, "in_frame": px is not None and 0 <= px[0] < w and 0 <= px[1] < h,
                       "camera_forward_m": depth}
        rows.append({"mount": name, "landmarks": lms})
    proto.update(schema="quan-near-wheel-runtime-view-preflight-v5", status="locked_not_captured",
                 supersedes_protocol=str(V2), mounts=mounts,
                 supersession_reason="v2 top-down/outward mounts failed locked visual gate (tyre hides contact centre); "
                                     "v5 = inner low mounts aimed at the contact/inside-1m midpoint; complements v4 front_low_out "
                                     "for crossed frames where the stripe is inside the wheel; Town04 only")
    out_p.write_text(json.dumps(proto, indent=2) + "\n", encoding="utf-8")
    proj = {"schema": "quan-near-wheel-static-projection-v5", "status": "projection_only_unverified_visibility",
            "protocol_sha256": hashlib.sha256(out_p.read_bytes()).hexdigest(), "rows": rows}
    (HERE / "static_projection_v5.json").write_text(json.dumps(proj, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({r["mount"]: {k: (v["pixel_xy"], v["in_frame"]) for k, v in r["landmarks"].items()} for r in rows}, indent=1))
    print(json.dumps(mounts, indent=1))


if __name__ == "__main__":
    main()
