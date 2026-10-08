"""Build camera_profile_v1 for an A73 LaneTeach session from RAW camera.json + frames.csv."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

CALIBRATION_METHOD = (
    "A73 sensor intrinsics scaled to video + centre principal point + gravity pitch"
    " + user height estimate (not calibrated)"
)


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


def scale_intrinsics(sensor_fx: float, sensor_fy: float, active_w: int, video_w: int, video_h: int) -> dict:
    """Centre 16:9 crop of 4:3 active array, then scale to video size."""
    scale = float(video_w) / float(active_w)
    crop_h = active_w * 9 / 16
    return {
        "scale": scale,
        "crop_height_px": crop_h,
        "fx": float(sensor_fx) * scale,
        "fy": float(sensor_fy) * scale,
        "cx": float(video_w) / 2.0,
        "cy": float(video_h) / 2.0,
    }


def median_gravity_attitude(frames_csv: Path, min_speed_mps: float = 3.0) -> tuple[float, float]:
    pitches: list[float] = []
    rolls: list[float] = []
    with Path(frames_csv).open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                speed = float(row["speed_mps"])
            except (KeyError, TypeError, ValueError):
                continue
            if speed <= min_speed_mps:
                continue
            pitches.append(float(row["pitch_deg"]))
            rolls.append(float(row["roll_deg"]))
    if not pitches:
        raise SystemExit(f"no frames.csv rows with speed_mps > {min_speed_mps} in {frames_csv}")
    return float(statistics.median(pitches)), float(statistics.median(rolls))


def write_pitch_series(frames_csv: Path, out_csv: Path) -> int:
    refuse_overwrite(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    partial = out_csv.with_name(out_csv.name + ".partial")
    n = 0
    with Path(frames_csv).open(encoding="utf-8-sig", newline="") as fh, partial.open(
        "w", encoding="utf-8", newline=chr(10)
    ) as out:
        w = csv.DictWriter(out, fieldnames=["video_ms", "pitch_deg", "roll_deg"])
        w.writeheader()
        for row in csv.DictReader(fh):
            w.writerow({
                "video_ms": row.get("video_ms", ""),
                "pitch_deg": row.get("pitch_deg", ""),
                "roll_deg": row.get("roll_deg", ""),
            })
            n += 1
    partial.replace(out_csv)
    return n


def build_camera_profile(
    *,
    raw_root: Path,
    session: str,
    video_wh: tuple[int, int],
    height_m: float,
    height_source: str,
    out_json: Path,
    pitch_sign: float = 1.0,
) -> dict:
    raw_root = Path(raw_root)
    out_json = Path(out_json)
    refuse_overwrite(out_json)
    sidecar = out_json.with_name(out_json.stem + "_pitch_series.csv")
    refuse_overwrite(sidecar)

    cam_path = raw_root / "raw" / "Documents" / "LaneTeach" / session / "camera.json"
    frames_path = raw_root / "raw" / "Documents" / "LaneTeach" / session / "frames.csv"
    setup_path = raw_root / "vehicle_setup.json"
    cam = json.loads(cam_path.read_text(encoding="utf-8"))
    fx_s, fy_s, cx_s, cy_s, _s = cam["intrinsics_fx_fy_cx_cy_s"]
    active = cam.get("active_array") or [0, 0, cam["pixel_array_size"][0], cam["pixel_array_size"][1]]
    active_w = int(active[2] - active[0]) if len(active) == 4 else int(cam["pixel_array_size"][0])
    video_w, video_h = int(video_wh[0]), int(video_wh[1])
    K = scale_intrinsics(float(fx_s), float(fy_s), active_w, video_w, video_h)
    g_pitch, g_roll = median_gravity_attitude(frames_path)
    camera_pitch = float(g_pitch) * float(pitch_sign)
    notes = [
        "Assumptions:",
        f"- active_array width {active_w} px; video {video_w}x{video_h}; scale={K['scale']}",
        f"- centred 16:9 crop of 4:3 active array; crop_height={K['crop_height_px']}",
        "- camera.json cx=cy=0 treated as unknown -> principal point at video centre",
        "- distortion coefficients set to zeros (unknown)",
        f"- gravity_pitch_deg_median={g_pitch} (raw from frames.csv); camera_pitch_deg = gravity * pitch_sign({pitch_sign})",
        f"- camera_roll_deg = median gravity roll for speed_mps>3 -> {g_roll}",
        f"- camera_height_m={height_m} from: {height_source}",
        "- camera_yaw_deg=0; offset_from_vehicle_center_m=0 (windshield centre / forward)",
        "- calibration_valid=false (not a surveyed calibration)",
    ]
    if setup_path.is_file():
        notes.append(f"- vehicle_setup.json present: {setup_path.name}")
    n_series = write_pitch_series(frames_path, sidecar)
    doc = {
        "schema": "camera-profile-v1",
        "camera_id": f"a73_{session}",
        "image_width": video_w,
        "image_height": video_h,
        "fx": K["fx"],
        "fy": K["fy"],
        "cx": K["cx"],
        "cy": K["cy"],
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
        "camera_height_m": float(height_m),
        "camera_pitch_deg": camera_pitch,
        "camera_yaw_deg": 0.0,
        "camera_roll_deg": float(g_roll),
        "camera_offset_from_vehicle_center_m": 0.0,
        "calibration_method": CALIBRATION_METHOD,
        "calibration_error": 0.0,
        "calibration_valid": False,
        "source": f"A73 RAW session {session}; height_source={height_source}",
        "notes": chr(10).join(notes),
    }
    # camera_profile_v1 rejects unknown keys -> calibration evidence goes to a sidecar next to the profile
    side = {
        "schema": "camera-profile-calibration-sidecar-v1",
        "camera_id": doc["camera_id"],
        "profile_file": out_json.name,
        "gravity_pitch_deg_median": float(g_pitch),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    partial = out_json.with_name(out_json.name + ".partial")
    partial.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + chr(10), encoding="utf-8", newline=chr(10))
    partial.replace(out_json)
    side_path = out_json.with_name(out_json.stem + ".calibration.json")
    side_path.write_text(json.dumps(side, indent=2, ensure_ascii=False) + chr(10), encoding="utf-8", newline=chr(10))
    return {"calibration_sidecar": str(side_path), "out": str(out_json), "pitch_series": str(sidecar), "n_pitch_rows": n_series,
            "gravity_pitch_deg_median": g_pitch, "camera_pitch_deg": camera_pitch, "scale": K["scale"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--video-wh", type=int, nargs=2, required=True, metavar=("W", "H"))
    ap.add_argument("--height-m", type=float, required=True)
    ap.add_argument("--height-source", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pitch-sign", type=float, default=1.0)
    a = ap.parse_args(argv)
    summary = build_camera_profile(
        raw_root=a.raw, session=a.session, video_wh=tuple(a.video_wh),
        height_m=a.height_m, height_source=a.height_source, out_json=a.out,
        pitch_sign=a.pitch_sign,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

