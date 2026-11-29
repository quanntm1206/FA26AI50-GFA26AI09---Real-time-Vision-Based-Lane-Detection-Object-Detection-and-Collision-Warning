"""amendment 30: CARLA FCW / FA captures -> phone replay clips (same manifest format as kitti_replay_prepare.py).

Each episode folder <capture>/frames/<episode>/%06d.jpg (10 Hz, 1280x720, CARLA 0.9.16 Town04) becomes <out>/<episode>.mp4 (libx264,
yuv420p, GOP 10, 10 fps). The manifest carries the run extras from <capture>/camera.json (fy, cx, cy, cam_h, bumper_m 0, every_frame
replay, lane off, thermal uncapped) and, per clip, the capture name and episode for the GT (<capture>/frames.jsonl: gt_gap_m,
gt_speed_mps, lead_speed_mps, inpath_actor_id per frame). Clips stay outside the repo.

  python scripts/phone/carla_replay_prepare.py --capture E:/FA26AI71_Quan/carla_captures/capture_fcw_v1 \
      --capture E:/FA26AI71_Quan/carla_captures/capture_fa_v1 --out E:/adastest_data/carla_replay --crf 18
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

FPS = 10


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_extras(cam: dict) -> dict:
    return {"fy": f"{cam['fy']}", "cx": f"{cam['cx']}", "cy": f"{cam['cy']}", "cam_h": f"{cam['camera_height_m']}", "bumper_m": "0",
            "replay_pace": "every_frame", "lane": "off", "thermal_policy": "uncapped"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--capture", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--limit", type=int, default=0, help="first N episodes per capture (0 = all)")
    a = ap.parse_args(argv)
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg, "ffmpeg not on PATH"
    a.out.mkdir(parents=True, exist_ok=True)
    clips = []
    for cap in a.capture:
        cam = json.loads((cap / "camera.json").read_text(encoding="utf-8"))
        eps = sorted(p for p in (cap / "frames").iterdir() if p.is_dir())
        if a.limit:
            eps = eps[:a.limit]
        for ep in eps:
            frames = sorted(ep.glob("*.jpg"))
            out = a.out / f"{cap.name}__{ep.name}.mp4"
            if not out.exists():
                subprocess.run([ffmpeg, "-v", "error", "-y", "-framerate", str(FPS), "-i", str(ep / "%06d.jpg"), "-c:v", "libx264",
                                "-crf", str(a.crf), "-preset", "medium", "-pix_fmt", "yuv420p", "-g", str(FPS), str(out)], check=True)
            clips.append({"seq": f"{cap.name}__{ep.name}", "file": out.name, "capture": cap.name, "episode": ep.name,
                          "n_frames": len(frames), "img_w": cam["image_width"], "img_h": cam["image_height"],
                          "fx": cam["fx"], "fy": cam["fy"], "cx": cam["cx"], "cy": cam["cy"], "cam_h": cam["camera_height_m"],
                          "fps": FPS, "bytes": out.stat().st_size, "sha256": sha256(out), "extras": run_extras(cam)})
            print(json.dumps({"clip": out.name, "frames": len(frames), "bytes": out.stat().st_size}), flush=True)
    man = {"version": "kitti_replay_v1", "source": [str(c) for c in a.capture], "crf": a.crf,
           "sequences": [c["seq"] for c in clips], "clips": clips}
    (a.out / "kitti_replay_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({"clips": len(clips), "bytes": sum(c["bytes"] for c in clips)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
