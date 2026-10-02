"""Bounded Town04 pose-snapshot capture for *visibility review*, not labels.

No capture is attempted unless the separate host resource preflight passes.
The static projection, CARLA pose, and semantic/depth sensors are not predictor
inputs and must not be interpreted as wheel/stripe contact ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from queue import Empty, Queue

import cv2
import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


PROTOCOL_DEFAULT = Path(r"E:/FA26AI71_Quan/artifacts/lane/intrusion_next/bj_near_wheel_runtime_view_preflight_20261001/protocol_v2.json")


def load_protocol(path: Path) -> tuple[dict, list[tuple[str, Path]]]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("schema") not in ("quan-near-wheel-runtime-view-preflight-v2", "quan-near-wheel-runtime-view-preflight-v4", "quan-near-wheel-runtime-view-preflight-v5"):
        raise ValueError("unexpected protocol schema")
    if protocol.get("status") != "locked_not_captured":
        raise ValueError("protocol is not locked")
    if protocol.get("side") != "right" or protocol.get("town05") != "not_used":
        raise ValueError("unsupported side or Town05 use")
    source = Path(protocol["source_capture"])
    report = source / "capture_report.json"
    if not report.is_file() or sha256(report) != protocol["source_capture_report_sha256"]:
        raise ValueError("source capture report hash mismatch")
    if len(protocol["mounts"]) * len(protocol["frames"]) != protocol["expected_rows"]:
        raise ValueError("expected row count mismatch")
    if len(set(protocol["frames"])) != len(protocol["frames"]):
        raise ValueError("duplicate source frame")
    if len(set(protocol["mounts"])) != len(protocol["mounts"]):
        raise ValueError("duplicate mount")
    if protocol["max_bytes"] > 200_000_000 or protocol["max_seconds"] > 900:
        raise ValueError("resource cap exceeds locked pilot")
    rows: list[tuple[str, Path]] = []
    for frame in protocol["frames"]:
        sample_id = f"development__curve__right__cross_return__s301__f{frame:03d}"
        record_path = source / "sealed_oracle" / f"{sample_id}.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("sample_id") != sample_id:
            raise ValueError(f"sample ID mismatch: {sample_id}")
        pose = record.get("vehicle_pose", {})
        if len(pose.get("location", [])) != 3 or len(pose.get("rotation", [])) != 3:
            raise ValueError(f"invalid source pose: {sample_id}")
        rows.append((sample_id, record_path))
    return protocol, rows


def check_resource_gate(_unused: Path | None = None) -> dict:
    """v3 server-aware gate (CARLA already running): free commit >= 3 GiB and a CarlaUE4 process alive.

    v2 demanded >= 5 GiB free physical RAM, which can never hold while CARLA itself is resident.
    """
    import ctypes
    from datetime import datetime, timezone

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    st = MEMORYSTATUSEX(); st.dwLength = ctypes.sizeof(st)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        raise RuntimeError("GlobalMemoryStatusEx failed")
    tasks = subprocess.run(["tasklist", "/FI", "IMAGENAME eq CarlaUE4-Win64-Shipping.exe", "/NH"],
                           capture_output=True, text=True, check=False).stdout
    report = {"status": "resource_preflight_pass", "checked_utc": datetime.now(timezone.utc).isoformat(),
              "free_commit_gb": round(st.ullAvailPageFile / 2**30, 3),
              "free_physical_gb": round(st.ullAvailPhys / 2**30, 3),
              "carla_running": "CarlaUE4" in tasks}
    if report["free_commit_gb"] < 3 or not report["carla_running"]:
        raise RuntimeError(f"resource preflight blocked: {report}")
    return report


def _get_frame(queue: Queue, frame: int, kind: str):
    while True:
        try:
            image = queue.get(timeout=30)
        except Empty as exc:
            raise RuntimeError(f"{kind} sensor timeout at {frame}") from exc
        if image.frame == frame:
            return image
        if image.frame > frame:
            raise RuntimeError(f"{kind} sensor skipped frame {frame}")


def _semantic_tags(image) -> np.ndarray:
    raw = np.frombuffer(image.raw_data, dtype=np.uint8)
    if raw.size != image.width * image.height * 4:
        raise ValueError("semantic byte count mismatch")
    return raw.reshape(image.height, image.width, 4)[:, :, 2].copy()


def _depth_m(image) -> np.ndarray:
    raw = np.frombuffer(image.raw_data, dtype=np.uint8)
    if raw.size != image.width * image.height * 4:
        raise ValueError("depth byte count mismatch")
    bgra = raw.reshape(image.height, image.width, 4)
    red, green, blue = (bgra[:, :, i].astype(np.uint32) for i in (2, 1, 0))
    return (1000.0 * (red + 256 * green + 65536 * blue) / 16777215.0).astype(np.float32)


def capture(protocol_path: Path, output: Path, gate_script: Path, host: str, port: int) -> dict:
    protocol, selected = load_protocol(protocol_path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite run: {output}")
    readiness = check_resource_gate()
    import carla

    client = carla.Client(host, port)
    client.set_timeout(30)
    world = client.get_world()
    if not world.get_map().name.endswith("/Town04_Opt"):
        raise RuntimeError("preflight requires Town04_Opt; Town05 must remain untouched")
    old_settings = world.get_settings()
    output.mkdir(parents=True)
    start = time.monotonic()
    actor = None
    sensors = []
    rows = []
    bytes_written = 0
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.1
        world.apply_settings(settings)
        blueprint = world.get_blueprint_library().find(protocol["vehicle"])
        first = json.loads(selected[0][1].read_text(encoding="utf-8"))["vehicle_pose"]
        loc = first["location"]
        actor = world.try_spawn_actor(blueprint, carla.Transform(
            carla.Location(x=loc[0], y=loc[1], z=loc[2] + 1.0)))
        if actor is None:
            raise RuntimeError("vehicle spawn failed")
        actor.set_simulate_physics(False)
        width, height = protocol["frame_size"]
        for mount_name, mount in protocol["mounts"].items():
            if time.monotonic() - start > protocol["max_seconds"]:
                raise TimeoutError("capture time cap exceeded")
            queues = {}
            try:
                transform = carla.Transform(
                    carla.Location(x=mount["x"], y=mount["y"], z=mount["z"]),
                    carla.Rotation(pitch=mount["pitch"], yaw=mount["yaw"]),
                )
                for kind in ("rgb", "semantic_segmentation", "depth"):
                    bp = world.get_blueprint_library().find("sensor.camera." + kind)
                    for key, value in (("image_size_x", width), ("image_size_y", height),
                                       ("fov", mount["fov"]), ("sensor_tick", 0.0)):
                        bp.set_attribute(key, str(value))
                    sensor = world.spawn_actor(bp, transform, attach_to=actor)
                    queue: Queue = Queue()
                    sensor.listen(queue.put)
                    sensors.append(sensor)
                    queues[kind] = queue
                for _ in range(8):
                    frame = world.tick()
                    for kind, queue in queues.items():
                        _get_frame(queue, frame, kind)
                for sample_id, pose_path in selected:
                    if time.monotonic() - start > protocol["max_seconds"]:
                        raise TimeoutError("capture time cap exceeded")
                    pose = json.loads(pose_path.read_text(encoding="utf-8"))["vehicle_pose"]
                    actor.set_transform(carla.Transform(
                        carla.Location(*pose["location"]), carla.Rotation(*pose["rotation"])))
                    for _ in range(2):
                        frame = world.tick()
                        images = {kind: _get_frame(queue, frame, kind)
                                  for kind, queue in queues.items()}
                    if len({(v.frame, v.timestamp, v.width, v.height)
                            for v in images.values()}) != 1:
                        raise RuntimeError("sensor synchronization mismatch")
                    stem = f"{mount_name}__{sample_id}"
                    paths = {
                        "rgb": output / "images" / f"{stem}.png",
                        "semantic": output / "semantic_tags" / f"{stem}.png",
                        "depth": output / "depth" / f"{stem}.npz",
                    }
                    for path in paths.values():
                        path.parent.mkdir(parents=True, exist_ok=True)
                    images["rgb"].save_to_disk(str(paths["rgb"]))
                    tags = _semantic_tags(images["semantic_segmentation"])
                    if not cv2.imwrite(str(paths["semantic"]), tags):
                        raise RuntimeError("semantic write failed")
                    depth = _depth_m(images["depth"])
                    np.savez_compressed(paths["depth"], depth_m=depth)
                    bytes_written += sum(path.stat().st_size for path in paths.values())
                    if bytes_written > protocol["max_bytes"]:
                        raise RuntimeError("capture byte cap exceeded; partial run is incomplete")
                    rows.append({
                        "sample_id": sample_id,
                        "mount": mount_name,
                        "frame": images["rgb"].frame,
                        "timestamp_ns": round(images["rgb"].timestamp * 1e9),
                        "paths": {key: str(value) for key, value in paths.items()},
                        "sha256": {key: sha256(value) for key, value in paths.items()},
                        "roadline_pixels": int(np.count_nonzero(tags == 24)),
                        "car_pixels": int(np.count_nonzero(tags == 14)),
                    })
            finally:
                for sensor in sensors:
                    sensor.stop()
                    sensor.destroy()
                sensors.clear()
    finally:
        for sensor in sensors:
            sensor.stop()
            sensor.destroy()
        if actor is not None:
            actor.destroy()
        world.apply_settings(old_settings)
    if len(rows) != protocol["expected_rows"]:
        raise RuntimeError("unexpected capture row count")
    report = {
        "schema": "quan-near-wheel-render-capture-v3",
        "status": "captured_unreviewed",
        "claim_scope": "Town04 pose snapshots for visibility only; not continuous labels or crossing metric",
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256(protocol_path),
        "readiness": readiness,
        "simulator_assisted": True,
        "warnings_enabled": False,
        "source_pose_use": "snapshot replay only; never label or predictor input",
        "bytes_written": bytes_written,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "rows": rows,
    }
    (output / "capture_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_DEFAULT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--readiness-script", type=Path, default=None, help="ignored in v3 (server-aware gate)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2018)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    protocol, selected = load_protocol(args.protocol)
    if args.dry_run:
        print(json.dumps({
            "status": "dry_run_only", "protocol_sha256": sha256(args.protocol),
            "source_poses_verified": len(selected), "mounts": list(protocol["mounts"]),
            "expected_rows": protocol["expected_rows"], "warnings_enabled": False,
        }))
        return
    if args.output is None:
        parser.error("--output is required for capture")
    try:
        print(json.dumps(capture(args.protocol, args.output, args.readiness_script,
                                 args.host, args.port)))
    except Exception as exc:
        # A failed capture can leave partial images. Never let that directory
        # masquerade as a successful run, and never overwrite a previous run.
        if args.output.is_dir() and not (args.output / "capture_report.json").exists():
            failure = args.output / "incomplete.json"
            if not failure.exists():
                failure.write_text(json.dumps({
                    "schema": "quan-near-wheel-render-capture-v3",
                    "status": "incomplete",
                    "reason": type(exc).__name__,
                    "message": str(exc),
                    "warnings_enabled": False,
                }, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
