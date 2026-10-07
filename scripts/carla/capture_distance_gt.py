"""Capture a CARLA test set with exact distance ground truth (handoff FUS-03, gt_source = carla_actor_geometry).

Runs in the CARLA venv (Python 3.12 + carla 0.9.16 wheel); needs a running server (CarlaUE4.exe -RenderOffScreen).
Writes <out>/frames/<i>.png, <out>/inst/<i>.png (instance segmentation, for the oracle-mask row),
<out>/gt.jsonl (one line per visible vehicle/pedestrian) and <out>/camera.json.
Usage: python scripts/carla/capture_distance_gt.py --config configs/data/carla.yaml --out <dir>
This set is for testing only: nothing (priors, thresholds) is tuned on it.
"""

from __future__ import annotations

import argparse
import json
import queue
import random
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from geodepth.data.carla_geometry import fov_to_fx, nearest_longitudinal, project_box  # noqa: E402

BASE_TYPE_TO_BROAD = {
    "car": "car",
    "van": "car",
    "truck": "truck",
    "bus": "bus",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
}


def visible_fraction(inst_bgra: np.ndarray, box, actor_id: int) -> float:
    """Fraction of the projected box covered by this actor in the instance-segmentation image.

    CARLA docs: R = semantic tag, G and B = instance id, without stating the byte order; both orders are tried.
    """
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    patch = inst_bgra[y1:y2, x1:x2].astype(np.int32)
    if patch.size == 0:
        return 0.0
    b, g = patch[..., 0], patch[..., 1]
    target = actor_id & 0xFFFF
    return float(max(np.mean((g | (b << 8)) == target), np.mean((b | (g << 8)) == target)))


def main() -> None:
    import carla

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/carla.yaml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "frames").mkdir()
    (out / "inst").mkdir()
    rng = random.Random(cfg["seed"])

    client = carla.Client(cfg.get("host", "localhost"), int(cfg.get("port", 2000)))
    client.set_timeout(60.0)
    world = client.load_world(cfg["town"])
    settings = world.get_settings()
    settings.synchronous_mode, settings.fixed_delta_seconds = True, cfg["sync_delta_s"]
    world.apply_settings(settings)
    tm = client.get_trafficmanager(int(cfg.get("tm_port", 8000)))
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(cfg["seed"])
    bp = world.get_blueprint_library()
    spawns = world.get_map().get_spawn_points()
    rng.shuffle(spawns)
    actors = []
    try:
        ego = world.spawn_actor(bp.find(cfg["ego_blueprint"]), spawns[0])
        actors.append(ego)
        ego.set_autopilot(True, tm.get_port())
        vehicle_bps = [b for b in bp.filter("vehicle.*") if b.has_attribute("base_type")]
        for sp in spawns[1 : 1 + cfg["n_vehicles"]]:
            npc = world.try_spawn_actor(rng.choice(vehicle_bps), sp)
            if npc:
                npc.set_autopilot(True, tm.get_port())
                actors.append(npc)
        w, h = cfg["image_wh"]
        cam_tf = carla.Transform(carla.Location(x=cfg["camera_x_m"], z=cfg["camera_height_m"]))
        sensors, queues = {}, {}
        for name, kind in (("rgb", "sensor.camera.rgb"), ("inst", "sensor.camera.instance_segmentation")):
            b = bp.find(kind)
            b.set_attribute("image_size_x", str(w))
            b.set_attribute("image_size_y", str(h))
            b.set_attribute("fov", str(cfg["fov_deg"]))
            s = world.spawn_actor(b, cam_tf, attach_to=ego)
            q: queue.Queue = queue.Queue()
            s.listen(q.put)
            sensors[name], queues[name] = s, q
            actors.append(s)
        f = fov_to_fx(w, cfg["fov_deg"])
        cx, cy = w / 2.0, h / 2.0
        (out / "camera.json").write_text(
            json.dumps(
                {
                    "fx": f,
                    "fy": f,
                    "cx": cx,
                    "cy": cy,
                    "image_wh": [w, h],
                    "camera_height_m": cfg["camera_height_m"],
                    "fov_deg": cfg["fov_deg"],
                    "town": cfg["town"],
                    "seed": cfg["seed"],
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        n_saved, tick = 0, 0
        gt_fh = (out / "gt.jsonl").open("w", encoding="utf-8", newline="\n")
        while n_saved < cfg["n_frames"]:
            frame = world.tick()
            tick += 1
            imgs = {k: q.get(timeout=30.0) for k, q in queues.items()}
            if (
                any(im.frame != frame for im in imgs.values())
                or tick < cfg["warmup_ticks"]
                or tick % cfg["save_every_ticks"]
            ):
                continue
            rgb = np.frombuffer(imgs["rgb"].raw_data, np.uint8).reshape(h, w, 4)[..., :3]
            inst = np.frombuffer(imgs["inst"].raw_data, np.uint8).reshape(h, w, 4)
            w2c = np.array(sensors["rgb"].get_transform().get_inverse_matrix())
            rows = []
            for a in world.get_actors().filter("vehicle.*"):
                if a.id == ego.id:
                    continue
                verts = np.array([[v.x, v.y, v.z] for v in a.bounding_box.get_world_vertices(a.get_transform())])
                box = project_box(w2c, verts, f, cx, cy, (w, h))
                if box is None or box[3] - box[1] < cfg["min_box_h_px"]:
                    continue
                gt = nearest_longitudinal(w2c, verts)
                if not 0 < gt <= cfg["max_range_m"]:
                    continue
                visible = visible_fraction(inst, box, a.id)
                if visible < cfg["min_visible_fraction"]:
                    continue
                truncated = box[0] <= 0 or box[1] <= 0 or box[2] >= w or box[3] >= h
                rows.append(
                    {
                        "frame": n_saved,
                        "actor_id": a.id,
                        "type_id": a.type_id,
                        "base_type": a.attributes.get("base_type", ""),
                        "broad_class": BASE_TYPE_TO_BROAD.get(a.attributes.get("base_type", ""), "car"),
                        "bbox_xyxy": box,
                        "gt_nearest_m": gt,
                        "visible_fraction": visible,
                        "truncated": truncated,
                    }
                )
            from PIL import Image

            Image.fromarray(rgb[..., ::-1]).save(out / "frames" / f"{n_saved:06d}.png")
            Image.fromarray(inst[..., :3][..., ::-1]).save(out / "inst" / f"{n_saved:06d}.png")
            for r in rows:
                gt_fh.write(json.dumps(r) + "\n")
            n_saved += 1
            if n_saved % 25 == 0:
                print("saved", n_saved, flush=True)
        gt_fh.close()
    finally:
        for a in actors:
            try:
                if hasattr(a, "stop"):
                    a.stop()
                a.destroy()
            except Exception:  # noqa: BLE001
                pass
        settings.synchronous_mode = False
        world.apply_settings(settings)
    print(out)


if __name__ == "__main__":
    main()
