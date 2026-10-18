# -*- coding: utf-8 -*-
"""Minimal CARLA 0.9.16 Town04 capture helpers matching camera-profile-v1 / frames.jsonl."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import carla
import numpy as np
from PIL import Image

CAMERA = {
    "image_width": 1280,
    "image_height": 720,
    "fx": 640.0,
    "fy": 640.0,
    "cx": 640.0,
    "cy": 360.0,
    "camera_height_m": 1.5,
    "camera_pitch_deg": 3.0,
}

WEATHER = {
    "ClearNoon": carla.WeatherParameters.ClearNoon,
    "ClearNight": carla.WeatherParameters.ClearNight,
    "WetCloudyNoon": carla.WeatherParameters.WetCloudyNoon,
    "SoftRainNoon": carla.WeatherParameters.SoftRainNoon,
    "SoftRainSunset": getattr(carla.WeatherParameters, "SoftRainSunset", carla.WeatherParameters.SoftRainNoon),
    "HardRainNoon": carla.WeatherParameters.HardRainNoon,
    "FoggyNoon": getattr(carla.WeatherParameters, "Foggy", carla.WeatherParameters.CloudyNoon),
}


def connect(host: str = "127.0.0.1", port: int = 2000, timeout: float = 120.0) -> carla.Client:
    c = carla.Client(host, port)
    c.set_timeout(timeout)
    return c


def load_town04(client: carla.Client) -> carla.World:
    client.set_timeout(120.0)
    try:
        world = client.get_world()
        if "Town04" not in world.get_map().name:
            world = client.load_world("Town04")
    except Exception:
        world = client.load_world("Town04")
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1
    world.apply_settings(settings)
    return world


def set_weather(world: carla.World, name: str) -> None:
    params = WEATHER.get(name)
    if params is None:
        # SoftRainNoon fallback composition
        params = carla.WeatherParameters(
            cloudiness=80.0,
            precipitation=40.0,
            precipitation_deposits=40.0,
            wind_intensity=30.0,
            sun_azimuth_angle=0.0,
            sun_altitude_angle=45.0,
            fog_density=5.0 if "Fog" in name else 0.0,
        )
    world.set_weather(params)


def fov_from_fx(fx: float, width: int) -> float:
    return math.degrees(2.0 * math.atan(width / (2.0 * fx)))


def spawn_ego_with_camera(world: carla.World, spawn_tf: carla.Transform):
    bp_lib = world.get_blueprint_library()
    veh_bp = bp_lib.filter("vehicle.lincoln.mkz_2020")
    if not veh_bp:
        veh_bp = bp_lib.filter("vehicle.*")
    ego = world.try_spawn_actor(veh_bp[0], spawn_tf)
    if ego is None:
        # offset spawn slightly
        spawn_tf.location.x += 2.0
        ego = world.spawn_actor(veh_bp[0], spawn_tf)

    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(CAMERA["image_width"]))
    cam_bp.set_attribute("image_size_y", str(CAMERA["image_height"]))
    cam_bp.set_attribute("fov", str(fov_from_fx(CAMERA["fx"], CAMERA["image_width"])))
    rel = carla.Transform(
        carla.Location(x=0.4, z=CAMERA["camera_height_m"]),
        carla.Rotation(pitch=-CAMERA["camera_pitch_deg"]),
    )
    cam = world.spawn_actor(cam_bp, rel, attach_to=ego)
    return ego, cam


def image_to_jpeg_bytes(image: carla.Image) -> bytes:
    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = array.reshape((image.height, image.width, 4))[:, :, :3][:, :, ::-1]  # BGRA->RGB
    from io import BytesIO

    buf = BytesIO()
    Image.fromarray(array).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def destroy_actors(actors: List[Any]) -> None:
    for a in actors:
        try:
            if a is not None:
                a.destroy()
        except Exception:
            pass


def write_camera_json(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cam = {
        "schema": "camera-profile-v1",
        "camera_id": "carla_safe_gap_v1",
        "image_width": CAMERA["image_width"],
        "image_height": CAMERA["image_height"],
        "fx": CAMERA["fx"],
        "fy": CAMERA["fy"],
        "cx": CAMERA["cx"],
        "cy": CAMERA["cy"],
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
        "camera_height_m": CAMERA["camera_height_m"],
        "camera_pitch_deg": CAMERA["camera_pitch_deg"],
        "camera_yaw_deg": 0.0,
        "camera_roll_deg": 0.0,
        "camera_offset_from_vehicle_center_m": 0.0,
        "calibration_method": "CARLA exact pinhole",
        "calibration_error": 0.0,
        "calibration_valid": True,
        "source": "CARLA 0.9.16 Town04",
    }
    (out_dir / "camera.json").write_text(json.dumps(cam, indent=2), encoding="utf-8")


def capture_episode(
    world: carla.World,
    episode: str,
    weather: str,
    n_frames: int,
    out_root: Path,
    setup_fn: Callable[[carla.World], Dict[str, Any]],
    step_fn: Callable[[carla.World, Dict[str, Any], int, float], Dict[str, Any]],
    dt: float = 0.1,
) -> List[dict]:
    """Run sync capture; setup_fn returns state dict with ego/cam/actors; step_fn advances scenario."""
    set_weather(world, weather)
    state = setup_fn(world)
    ego = state["ego"]
    cam = state["cam"]
    frames_dir = out_root / "frames" / episode
    frames_dir.mkdir(parents=True, exist_ok=True)

    latest = {"img": None}

    def _on_img(img):
        latest["img"] = img

    cam.listen(_on_img)
    rows: List[dict] = []
    try:
        for i in range(n_frames):
            world.tick()
            t_s = round(i * dt, 1)
            # wait briefly for image
            for _ in range(20):
                if latest["img"] is not None and latest["img"].frame >= 0:
                    break
                time.sleep(0.01)
            img = latest["img"]
            if img is None:
                continue
            fname = f"{i:06d}.jpg"
            (frames_dir / fname).write_bytes(image_to_jpeg_bytes(img))
            meta = step_fn(world, state, i, t_s)
            row = {
                "episode": episode,
                "frame_file": f"frames/{episode}/{fname}",
                "frame_id": f"{episode}_{i:06d}",
                "t_s": t_s,
                "gt_speed_mps": float(meta.get("gt_speed_mps", 0.0)),
                "lead_speed_mps": float(meta.get("lead_speed_mps", 0.0)),
                "gt_gap_m": float(meta.get("gt_gap_m", 0.0)),
                "weather": weather,
                "weather_adverse": bool(meta.get("weather_adverse", weather not in ("ClearNoon", "ClearNight"))),
                "lead_blueprint": meta.get("lead_blueprint"),
                "scenario": meta.get("scenario", "PED"),
                "phase": meta.get("phase", "approach"),
                "ego_kmh_target": float(meta.get("ego_kmh_target", 0.0)),
                "lead_kmh_target": float(meta.get("lead_kmh_target", 0.0)),
                "ped_lateral_m": meta.get("ped_lateral_m"),
                "ego_braking": bool(meta.get("ego_braking", False)),
            }
            rows.append(row)
            latest["img"] = None
    finally:
        try:
            cam.stop()
        except Exception:
            pass
        destroy_actors(state.get("actors", []) + [cam, ego])
    return rows
