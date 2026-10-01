"""CARLA-only third-view label capture for existing continuous lane episodes.

The temporary side camera is *supervision only*. The in-car predictor must not
read this view, its metadata, or CARLA pose/ground truth at inference time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from queue import Empty, Queue
import random


SCENARIOS = ("straight", "curve", "slope")
SIDES = ("left", "right")
SEEDS = (201, 211)
SHOTS = (("cross", 20), ("cross", 28), ("cross", 41), ("stay", 28))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_ids() -> list[str]:
    return [f"{scenario}__{side}__{maneuver}__s{seed}__f{frame:03d}"
            for scenario in SCENARIOS for side in SIDES for seed in SEEDS
            for maneuver, frame in SHOTS]


def image_for_tick(world, queue: Queue):
    frame = world.tick()
    while True:
        try:
            image = queue.get(timeout=30)
        except Empty as exc:
            raise RuntimeError(f"third-view camera timeout at frame {frame}") from exc
        if image.frame == frame:
            return image
        if image.frame > frame:
            raise RuntimeError(f"third-view camera skipped frame {frame}; got {image.frame}")


def capture(*, source: Path, output: Path, host: str, port: int,
            view: str = "side") -> dict:
    import carla

    if output.exists():
        raise FileExistsError(f"refuse to overwrite run: {output}")
    ids = selected_ids()
    records = {}
    for sample_id in ids:
        path = source / "records" / f"{sample_id}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        records[sample_id] = (json.loads(path.read_text(encoding="utf-8")), sha256(path))
    client = carla.Client(host, port)
    client.set_timeout(90)
    world = client.get_world()
    if not world.get_map().name.endswith("/Town04_Opt"):
        raise RuntimeError("expected Town04_Opt; do not silently load another map")
    original = world.get_settings()
    output.mkdir(parents=True)
    camera = actor = None
    captured = []
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.1
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        blueprint = world.get_blueprint_library().find("vehicle.audi.a2")
        start = records[ids[0]][0]["pose_world"]
        pose = carla.Transform(carla.Location(*start["location"]),
                               carla.Rotation(*start["rotation"]))
        # Recorded physics pose can intersect road mesh at spawn time; spawn
        # elevated, disable physics, then replay each exact recorded pose.
        pose.location.z += 1.0
        actor = world.try_spawn_actor(blueprint, pose)
        if actor is None:
            raise RuntimeError("vehicle spawn failed")
        actor.set_simulate_physics(False)
        bp = world.get_blueprint_library().find("sensor.camera.rgb")
        for attr, value in (("image_size_x", "1024"), ("image_size_y", "768"),
                            ("fov", "90"), ("sensor_tick", "0.0")):
            bp.set_attribute(attr, value)
        # Reattach for each side. Camera looks across the vehicle at wheels + marking.
        current_side = None
        queue: Queue = Queue()
        for sample_id in ids:
            row, record_hash = records[sample_id]
            side = row["side"]
            if side != current_side:
                if camera is not None:
                    camera.stop()
                    camera.destroy()
                    world.tick()
                sign = -1 if side == "left" else 1
                if view == "side":
                    mount = carla.Transform(carla.Location(x=0.5, y=sign * 5.0, z=4.0),
                                            carla.Rotation(pitch=-30.0, yaw=-sign * 90.0))
                elif view == "near_side":
                    mount = carla.Transform(carla.Location(x=0.5, y=sign * 3.0, z=4.0),
                                            carla.Rotation(pitch=-50.0, yaw=-sign * 90.0))
                elif view == "overhead":
                    mount = carla.Transform(carla.Location(x=0.0, y=0.0, z=10.0),
                                            carla.Rotation(pitch=-90.0))
                else:
                    raise ValueError("view must be side, near_side or overhead")
                camera = world.spawn_actor(bp, mount, attach_to=actor)
                queue = Queue()
                camera.listen(queue.put)
                current_side = side
            src = row["pose_world"]
            pose = carla.Transform(carla.Location(*src["location"]),
                                   carla.Rotation(*src["rotation"]))
            actor.set_transform(pose)
            image_for_tick(world, queue)
            image = image_for_tick(world, queue)
            image_path = output / "third_view" / f"{sample_id}.png"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image.save_to_disk(str(image_path))
            captured.append({"sample_id": sample_id, "side": side,
                             "third_view_path": str(image_path),
                             "third_view_sha256": sha256(image_path),
                             "onboard_image_path": row["image_path"],
                             "onboard_image_sha256": row["image_sha256"],
                             "source_record_sha256": record_hash,
                             "carla_frame": image.frame})
    finally:
        if camera is not None:
            camera.stop()
            camera.destroy()
        if actor is not None:
            actor.destroy()
        world.apply_settings(original)
    rng = random.Random(1701)
    order = list(range(len(captured)))
    rng.shuffle(order)
    blinded = [{"blind_id": f"V{i:03d}", "image_path": captured[index]["third_view_path"],
                "label": None, "visibility": "unreviewed"} for i, index in enumerate(order)]
    mapping = {f"V{i:03d}": captured[index]["sample_id"] for i, index in enumerate(order)}
    (output / "blinded_annotation_template.json").write_text(
        json.dumps(blinded, indent=2) + "\n", encoding="utf-8")
    (output / "blind_mapping.json").write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    report = {"schema": "carla-third-view-calibration-capture-v1", "status": "captured",
              "claim_scope": "CARLA same-route visual label study only",
              "third_view_training_only": True, "onboard_predictor_inputs_unchanged": True,
              "view": view,
              "map": world.get_map().name, "carla_version": client.get_server_version(),
              "source_root": str(source), "count": len(captured), "samples": captured}
    (output / "capture_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {"status": "captured", "count": len(captured), "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2002)
    parser.add_argument("--view", choices=("side", "near_side", "overhead"), default="side")
    args = parser.parse_args()
    print(json.dumps(capture(source=args.source, output=args.output,
                             host=args.host, port=args.port, view=args.view)))


if __name__ == "__main__":
    main()
