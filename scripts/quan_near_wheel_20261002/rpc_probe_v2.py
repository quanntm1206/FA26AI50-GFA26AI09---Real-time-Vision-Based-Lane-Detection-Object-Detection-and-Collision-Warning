"""Phase B RPC probe: connect, confirm actual map, verify one synchronous sensor frame.

Usage: python rpc_probe_v1.py --port 2018 --output rpc_probe_v1.json --deadline-s 300
Writes JSON once; never loads Town05; restores async settings before exit.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from queue import Empty, Queue

import carla


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2018)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--deadline-s", type=float, default=300)
    a = ap.parse_args()
    if a.output.exists():
        raise SystemExit("refusing to overwrite probe output")
    t0 = time.monotonic()
    out: dict = {"schema": "quan-carla-rpc-probe-v2", "status": "rpc_unavailable", "warning": "OFF"}
    world = None
    while time.monotonic() - t0 < a.deadline_s:
        try:
            client = carla.Client(a.host, a.port)
            client.set_timeout(10)
            out["server_version"] = client.get_server_version()
            world = client.get_world()
            break
        except RuntimeError as exc:
            out["last_error"] = str(exc)[:200]
            time.sleep(3)
    out["rpc_elapsed_s"] = round(time.monotonic() - t0, 1)
    if world is None:
        a.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return
    out["initial_map"] = world.get_map().name
    if not out["initial_map"].endswith("/Town04_Opt"):
        # CarlaUE4.exe ignores the map argument on this install; switch like scripts/run_quan_z1_capture.py does.
        t1 = time.monotonic()
        client.set_timeout(300)
        world = client.load_world("Town04_Opt")
        client.set_timeout(30)
        out["load_world_s"] = round(time.monotonic() - t1, 1)
    out["map"] = world.get_map().name
    out["status"] = "rpc_up_map_confirmed" if out["map"].endswith("/Town04_Opt") else "rpc_up_wrong_map"
    if out["status"] == "rpc_up_map_confirmed":
        old = world.get_settings()
        cam = None
        try:
            s = world.get_settings(); s.synchronous_mode = True; s.fixed_delta_seconds = 0.1
            world.apply_settings(s)
            bp = world.get_blueprint_library().find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", "320"); bp.set_attribute("image_size_y", "240")
            spawn = world.get_map().get_spawn_points()[0]
            cam = world.spawn_actor(bp, carla.Transform(spawn.location + carla.Location(z=2.0)))
            q: Queue = Queue(); cam.listen(q.put)
            frames = []
            for _ in range(5):
                tick = world.tick()
                try:
                    img = q.get(timeout=20)
                    frames.append({"tick": tick, "image_frame": img.frame, "match": img.frame == tick})
                except Empty:
                    frames.append({"tick": tick, "image_frame": None, "match": False})
            out["sensor_sync"] = frames
            out["sensor_sync_pass"] = all(f["match"] for f in frames)
            if not out["sensor_sync_pass"]:
                out["status"] = "rpc_up_sensor_sync_fail"
        finally:
            if cam is not None:
                cam.stop(); cam.destroy()
            world.apply_settings(old)
    a.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
