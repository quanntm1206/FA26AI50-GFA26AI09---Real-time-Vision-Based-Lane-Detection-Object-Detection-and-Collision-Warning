"""Lane boundaries -> ground plane (m) using CameraProfile + KITTI P2 helpers."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
for p in (SRC, REPO_ROOT):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

from adas_baselines.lane.intrusion import (  # noqa: E402
    CameraProfile,
    LaneIntrusionError,
    _rotation_matrix,
    project_image_points_to_ground,
)

CAMERA_PROFILE_SCHEMA = "camera-profile-v1"

_PROFILE_FIELDS = (
    "camera_id",
    "image_width",
    "image_height",
    "fx",
    "fy",
    "cx",
    "cy",
    "distortion_coefficients",
    "camera_height_m",
    "camera_pitch_deg",
    "camera_yaw_deg",
    "camera_roll_deg",
    "camera_offset_from_vehicle_center_m",
    "calibration_method",
    "calibration_error",
)

_KITTI_HEIGHT_SOURCE = (
    "KITTI setup: cameras 1.65 m above ground (Geiger et al. 2013, IJRR, "
    "https://www.cvlibs.net/publications/Geiger2013IJRR.pdf)"
)
_KITTI_LEVEL_NOTE = (
    "cameras mounted approximately level with the ground plane "
    "(https://www.cvlibs.net/datasets/kitti/setup.php)"
)


def _profile_from_mapping(data: dict[str, Any]) -> CameraProfile:
    kwargs: dict[str, Any] = {}
    for key in _PROFILE_FIELDS:
        if key not in data:
            raise ValueError(f"camera profile missing field: {key}")
        kwargs[key] = data[key]
    kwargs["image_width"] = int(kwargs["image_width"])
    kwargs["image_height"] = int(kwargs["image_height"])
    kwargs["fx"] = float(kwargs["fx"])
    kwargs["fy"] = float(kwargs["fy"])
    kwargs["cx"] = float(kwargs["cx"])
    kwargs["cy"] = float(kwargs["cy"])
    kwargs["distortion_coefficients"] = tuple(float(v) for v in kwargs["distortion_coefficients"])
    kwargs["camera_height_m"] = float(kwargs["camera_height_m"])
    kwargs["camera_pitch_deg"] = float(kwargs["camera_pitch_deg"])
    kwargs["camera_yaw_deg"] = float(kwargs["camera_yaw_deg"])
    kwargs["camera_roll_deg"] = float(kwargs["camera_roll_deg"])
    kwargs["camera_offset_from_vehicle_center_m"] = float(
        kwargs["camera_offset_from_vehicle_center_m"]
    )
    kwargs["calibration_method"] = str(kwargs["calibration_method"])
    kwargs["calibration_error"] = float(kwargs["calibration_error"])
    kwargs["camera_id"] = str(kwargs["camera_id"])
    return CameraProfile(**kwargs)


def load_camera_profile(path: str | Path) -> tuple[CameraProfile, dict[str, Any]]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("camera profile must be a JSON object")
    profile = _profile_from_mapping(doc)
    meta = {
        "schema": doc.get("schema", CAMERA_PROFILE_SCHEMA),
        "calibration_valid": bool(doc.get("calibration_valid", False)),
        "source": str(doc.get("source", "")),
    }
    if "notes" in doc:
        meta["notes"] = doc["notes"]
    # optional calibration sidecar <profile>.calibration.json (keys camera_profile_v1 does not allow)
    side_path = Path(path).with_name(Path(path).stem + ".calibration.json")
    if side_path.is_file():
        side = json.loads(side_path.read_text(encoding="utf-8"))
        if isinstance(side, dict) and side.get("lane_width_prior_m") is not None:  # ego corridor cold start
            meta["lane_width_prior_m"] = float(side["lane_width_prior_m"])
    return profile, meta


def save_camera_profile(profile: CameraProfile, meta: dict[str, Any], path: str | Path) -> None:
    out = Path(path)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite existing camera profile: {out}")
    doc = profile.to_dict()
    doc["distortion_coefficients"] = list(doc["distortion_coefficients"])
    doc["schema"] = meta.get("schema", CAMERA_PROFILE_SCHEMA)
    doc["calibration_valid"] = bool(meta["calibration_valid"])
    doc["source"] = str(meta["source"])
    if "notes" in meta and meta["notes"] is not None:
        doc["notes"] = meta["notes"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _parse_kitti_p2(calib_txt: Path) -> tuple[float, float, float, float]:
    text = calib_txt.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if line.startswith("P2:"):
            parts = line.split()[1:]
            if len(parts) != 12:
                raise ValueError(f"{calib_txt}: P2 must have 12 floats, got {len(parts)}")
            vals = [float(x) for x in parts]
            fx, fy, cx, cy = vals[0], vals[5], vals[2], vals[6]
            return fx, fy, cx, cy
    raise ValueError(f"{calib_txt}: missing P2: line")


def kitti_tracking_camera_profile(
    calib_txt: Path,
    image_wh: tuple[int, int],
    sequence: str,
) -> tuple[CameraProfile, dict[str, Any]]:
    fx, fy, cx, cy = _parse_kitti_p2(Path(calib_txt))
    w, h = int(image_wh[0]), int(image_wh[1])
    profile = CameraProfile(
        camera_id=f"kitti_tracking_{sequence}",
        image_width=w,
        image_height=h,
        fx=float(fx),
        fy=float(fy),
        cx=float(cx),
        cy=float(cy),
        distortion_coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
        camera_height_m=1.65,
        camera_pitch_deg=0.0,
        camera_yaw_deg=0.0,
        camera_roll_deg=0.0,
        camera_offset_from_vehicle_center_m=0.0,
        calibration_method="KITTI official P2 + nominal mounting height",
        calibration_error=0.0,
    )
    meta = {
        "schema": CAMERA_PROFILE_SCHEMA,
        "calibration_valid": True,
        "source": _KITTI_HEIGHT_SOURCE,
        "notes": _KITTI_LEVEL_NOTE,
    }
    return profile, meta


def _side_points_px(lane_row: dict[str, Any], side: str) -> list[list[float]] | None:
    for lane in lane_row.get("lanes") or []:
        if lane.get("ego_side") == side:
            pts = lane.get("points_px") or []
            return [[float(p[0]), float(p[1])] for p in pts]
    return None


def project_points_to_ground_np(points_px: Any, profile: CameraProfile) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised project_image_points_to_ground (same maths, z=0 plane, vehicle x-forward/y-left).

    Returns (xy[N, 2], ok[N]); ok is False where a pixel is not finite or its ray misses the ground in front of the
    camera (the cases where the scalar function raises LaneIntrusionError).
    """
    uv = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    ok = np.isfinite(uv).all(axis=1)
    uv = np.where(ok[:, None], uv, 0.0)
    rot = np.asarray(_rotation_matrix(profile), dtype=np.float64)
    base = np.stack(
        (np.ones(len(uv)), -(uv[:, 0] - profile.cx) / profile.fx, -(uv[:, 1] - profile.cy) / profile.fy), axis=1
    )
    d = base @ rot.T
    dz = d[:, 2]
    ok &= dz < -1e-9
    scale = np.where(ok, -profile.camera_height_m / np.where(ok, dz, -1.0), 0.0)
    ok &= scale > 0
    xy = np.stack((profile.camera_offset_from_vehicle_center_m + scale * d[:, 0], scale * d[:, 1]), axis=1)
    return xy, ok


def _project_side(
    points_px: list[list[float]],
    profile: CameraProfile,
    *,
    max_range_m: float,
) -> list[list[float]]:
    if not points_px:
        return []
    xy, ok = project_points_to_ground_np(points_px, profile)
    keep = ok & (xy[:, 0] > 0) & (xy[:, 0] <= max_range_m)
    xy = xy[keep]
    xy = xy[np.argsort(xy[:, 0], kind="stable")]
    return xy.tolist()


def _y_at(points: list[list[float]], x: float) -> float | None:
    if len(points) < 2:
        return None
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return float(y0)
            t = (x - x0) / (x1 - x0)
            return float(y0 + t * (y1 - y0))
    return None


def _boundary_order_ok(left: list[list[float]], right: list[list[float]]) -> bool:
    if len(left) < 2 or len(right) < 2:
        return False
    left_min, left_max = left[0][0], left[-1][0]
    right_min, right_max = right[0][0], right[-1][0]
    lo, hi = max(left_min, right_min), min(left_max, right_max)
    if hi < lo:
        return False
    xs = sorted({p[0] for p in left + right if lo <= p[0] <= hi})
    if not xs:
        xs = [0.5 * (lo + hi)]
    for x in xs:
        ly = _y_at(left, x)
        ry = _y_at(right, x)
        if ly is None or ry is None:
            return False
        if not (ly > ry):
            return False
    return True


def lane_row_to_ground(
    lane_row: dict[str, Any],
    profile: CameraProfile,
    *,
    max_range_m: float = 60.0,
    min_points: int = 2,
) -> dict[str, Any]:
    frame_id = lane_row.get("frame_id")
    timestamp_ns = int(lane_row.get("timestamp_ns", 0))
    base: dict[str, Any] = {
        "frame_id": frame_id,
        "timestamp_ns": timestamp_ns,
        "left_boundary_ground_points_m": [],
        "right_boundary_ground_points_m": [],
        "valid": False,
        "reason": None,
    }
    image_wh = lane_row.get("image_wh")
    if (
        not isinstance(image_wh, (list, tuple))
        or len(image_wh) != 2
        or int(image_wh[0]) != int(profile.image_width)
        or int(image_wh[1]) != int(profile.image_height)
    ):
        base["reason"] = "IMAGE_SIZE_MISMATCH"
        return base

    status = lane_row.get("status")
    if status != "ok":
        base["reason"] = f"LANE_STATUS_{status}"
        return base

    left_px = _side_points_px(lane_row, "ego_left")
    right_px = _side_points_px(lane_row, "ego_right")
    if left_px is None:
        base["reason"] = "MISSING_EGO_LEFT"
        return base
    if right_px is None:
        base["reason"] = "MISSING_EGO_RIGHT"
        return base

    left = _project_side(left_px, profile, max_range_m=max_range_m)
    right = _project_side(right_px, profile, max_range_m=max_range_m)
    if len(left) < min_points:
        left = []
    if len(right) < min_points:
        right = []
    base["left_boundary_ground_points_m"] = left
    base["right_boundary_ground_points_m"] = right
    if not left or not right:
        return base
    if not _boundary_order_ok(left, right):
        base["reason"] = "BOUNDARY_ORDER"
        return base
    base["valid"] = True
    base["reason"] = None
    return base


def detection_ground_contact(
    det: dict[str, Any], profile: CameraProfile
) -> tuple[float, float] | None:
    cp = det.get("contact_point_px")
    if not isinstance(cp, (list, tuple)) or len(cp) != 2:
        return None
    try:
        xyz = project_image_points_to_ground(((float(cp[0]), float(cp[1])),), profile)[0]
    except LaneIntrusionError:
        return None
    return float(xyz[0]), float(xyz[1])


def _image_wh_from_dir(image_dir: Path) -> tuple[int, int]:
    paths = sorted(
        [
            p
            for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ],
        key=lambda p: p.name,
    )
    if not paths:
        raise FileNotFoundError(f"no images in {image_dir}")
    raw = np.fromfile(str(paths[0]), dtype=np.uint8)
    if raw.size == 0:
        raise ValueError(f"empty image: {paths[0]}")
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"undecodable image: {paths[0]}")
    h, w = img.shape[:2]
    return int(w), int(h)


def _cli_kitti_profiles(args: argparse.Namespace) -> int:
    calib_dir = Path(args.calib_dir)
    image_dir = Path(args.image_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calibs = sorted(calib_dir.glob("*.txt"))
    if not calibs:
        print(f"no calib *.txt in {calib_dir}", file=sys.stderr)
        return 2
    n = 0
    for calib in calibs:
        sequence = calib.stem
        seq_images = image_dir / sequence
        if not seq_images.is_dir():
            print(f"missing image dir for sequence {sequence}: {seq_images}", file=sys.stderr)
            return 2
        wh = _image_wh_from_dir(seq_images)
        profile, meta = kitti_tracking_camera_profile(calib, wh, sequence)
        out_path = out_dir / f"{sequence}.json"
        try:
            save_camera_profile(profile, meta, out_path)
        except FileExistsError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        n += 1
    print(f"wrote {n} camera profiles -> {out_dir}")
    return 0


def _cli_project(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    if out_path.exists():
        print(f"refusing to overwrite existing --out: {out_path}", file=sys.stderr)
        return 2
    profile, _meta = load_camera_profile(args.camera)
    rows_out: list[dict[str, Any]] = []
    with Path(args.lane_frames).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            lane_row = json.loads(line)
            rows_out.append(lane_row_to_ground(lane_row, profile))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows_out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows_out)} rows -> {out_path}")
    return 0


def _run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_kitti = sub.add_parser(
        "kitti-profiles", help="Build camera-profile-v1 JSON from KITTI Tracking calib"
    )
    p_kitti.add_argument("--calib-dir", type=Path, required=True)
    p_kitti.add_argument("--image-dir", type=Path, required=True)
    p_kitti.add_argument("--out-dir", type=Path, required=True)
    p_kitti.set_defaults(func=_cli_kitti_profiles)

    p_proj = sub.add_parser("project", help="Project lane_frames.jsonl to ground plane")
    p_proj.add_argument("--lane-frames", type=Path, required=True)
    p_proj.add_argument("--camera", type=Path, required=True)
    p_proj.add_argument("--out", type=Path, required=True)
    p_proj.set_defaults(func=_cli_project)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(_run_cli())
