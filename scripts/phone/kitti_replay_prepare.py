"""KITTI Tracking replay clips for AdasTest group B (app_test_protocol_v1): one 10 fps H.264 mp4 per sequence + manifest.

image_02/<seq>/%06d.png -> kitti_<seq>.mp4 (libx264 CRF 12, yuv420p, every frame a 10 fps frame, GOP 10). yuv420p needs even
sizes, so odd widths/heights are padded on the right/bottom only (pixel coordinates of the labels are unchanged). The
manifest has the P2 intrinsics (fy, cx, cy), camera height 1.65 m, original + padded size, frame count and sha256 per clip,
and the adb extras each run needs. Videos stay outside the repo (KITTI licence, size).

  python scripts/phone/kitti_replay_prepare.py --kitti "E:/Đồ án/data/canonical/KITTI/Tracking/training" --out E:/adastest_data/kitti_replay
"""

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
from pathlib import Path

# Distance_TTC_v2 results/20261106T152526Z_ttc_standard/ttc_standard.json "sequences" (16 sequences; 0018/0019 overlap the
# Object Test D3 images; 0004/0009/0013 are not in the TTC evaluation set either)
SEQUENCES = ["0000", "0001", "0002", "0003", "0005", "0006", "0007", "0008",
             "0010", "0011", "0012", "0014", "0015", "0016", "0017", "0020"]
CAM_H_M = 1.65
FPS = 10


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def png_size(p: Path) -> tuple:
    with open(p, "rb") as f:
        return struct.unpack(">II", f.read(24)[16:24])


def read_p2(calib: Path) -> dict:
    for line in calib.read_text().splitlines():
        if line.startswith("P2:"):
            p = [float(x) for x in line.split()[1:]]
            return {"fx": p[0], "cx": p[2], "fy": p[5], "cy": p[6]}
    raise ValueError(f"no P2 in {calib}")


def padded(n: int) -> int:
    return n + (n % 2)


def extras(fy: float, cx: float, cy: float) -> dict:
    """Intent string extras of a group B run (range/ttc are added per variant)."""
    return {"fy": f"{fy}", "cx": f"{cx}", "cy": f"{cy}", "cam_h": f"{CAM_H_M}", "bumper_m": "0", "replay_pace": "every_frame",
            "lane": "off", "thermal_policy": "uncapped"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kitti", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", default=SEQUENCES)
    ap.add_argument("--crf", type=int, default=12)
    ap.add_argument("--stride", type=int, default=1, help="app_fps_protocol_v1 amendment 1: keep every N-th KITTI frame (clip 10/N fps); "
                    "pts stay k*N/10 s so tracks.csv video_ms maps to the KITTI frame unchanged")
    a = ap.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg, "ffmpeg not on PATH"
    a.out.mkdir(parents=True, exist_ok=True)
    clips = []
    for seq in a.seqs:
        frames = sorted((a.kitti / "image_02" / seq).glob("*.png"))
        w, h = png_size(frames[0])
        cal = read_p2(a.kitti / "calib" / f"{seq}.txt")
        st = a.stride
        out = a.out / (f"kitti_{seq}.mp4" if st == 1 else f"kitti_{seq}_s{st}.mp4")
        src = list(range(0, len(frames), st))
        vf = f"pad={padded(w)}:{padded(h)}:0:0" if st == 1 else \
            f"select='not(mod(n\\,{st}))',setpts=N*{st}/{FPS}/TB,pad={padded(w)}:{padded(h)}:0:0"
        if not out.exists():
            subprocess.run([ffmpeg, "-v", "error", "-y", "-framerate", str(FPS), "-i", str(a.kitti / "image_02" / seq / "%06d.png"),
                            "-vf", vf, "-c:v", "libx264", "-crf", str(a.crf), "-preset", "slow", "-pix_fmt", "yuv420p",
                            "-g", str(FPS), "-r", f"{FPS}/{st}", str(out)], check=True)
        clips.append({"seq": seq, "file": out.name, "n_frames": len(src), "img_w": w, "img_h": h, "stride": st, "source_frames": src,
                      "pad_w": padded(w), "pad_h": padded(h), **cal, "cam_h": CAM_H_M, "fps": FPS / st,
                      "bytes": out.stat().st_size, "sha256": sha256(out), "extras": extras(cal["fy"], cal["cx"], cal["cy"])})
        print(seq, w, h, len(frames), out.stat().st_size)
    man = {"version": "kitti_replay_v1", "source": str(a.kitti), "crf": a.crf, "sequences": a.seqs, "clips": clips}
    (a.out / "kitti_replay_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
