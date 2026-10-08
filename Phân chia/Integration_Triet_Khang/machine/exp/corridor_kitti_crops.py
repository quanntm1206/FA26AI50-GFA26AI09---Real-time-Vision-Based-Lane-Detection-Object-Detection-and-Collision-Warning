"""Usage: python corridor_kitti_crops.py <out.json> <KITTI/Tracking/training>
KITTI tracking dev (0000-0010): CLRNet lane -> EgoCorridor (10 fps, all frames) -> per frame corridor state + crop rect
(image bbox of the band centre +- 2.5 lane widths over x 3-80 m, i.e. ego + adjacent + watch, +32 px margin, down to the
image bottom). Output JSON consumed by the WSL detector experiment."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "runtime"), str(PKG.parents[1] / "src")]
import ego_corridor as ec  # noqa: E402
from lane_ground import kitti_tracking_camera_profile, lane_row_to_ground  # noqa: E402
from lane_runtime import LaneRuntime  # noqa: E402

K = Path(sys.argv[2])  # KITTI tracking training dir
OUT = Path(sys.argv[1])
rt = LaneRuntime.from_roles(PKG / "quan_provides" / "lane_roles.json")
res = {}
for s in range(11):
    seq = f"{s:04d}"
    paths = sorted((K / "image_02" / seq).glob("*.png"))
    img0 = cv2.imdecode(np.fromfile(str(paths[0]), np.uint8), cv2.IMREAD_COLOR)
    h, w = img0.shape[:2]
    prof, _ = kitti_tracking_camera_profile(K / "calib" / f"{seq}.txt", (w, h), seq)
    cor = ec.EgoCorridor()
    frames = {}
    for i, p in enumerate(paths):
        img = img0 if i == 0 else cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        ts = int(i * 1e8)
        lane_row = rt.infer(img, frame_id=f"{seq}_{i}", timestamp_ns=ts)
        g = lane_row_to_ground(lane_row, prof)
        st = cor.update(g, lane_row, prof, ts)
        xs = np.arange(3.0, 80.1, 1.0)
        band = []
        for x in xs:
            yc = ec._center_y(cor.coeffs, float(x))
            band += [[float(x), yc + 2.5 * cor.width_m], [float(x), yc - 2.5 * cor.width_m]]
        px = np.array(ec.ground_to_image(band, prof))
        if len(px):
            x0 = int(max(0, px[:, 0].min() - 32)); x1 = int(min(w, px[:, 0].max() + 32))
            y0 = int(max(0, px[:, 1].min() - 32))
        else:
            x0, x1, y0 = 0, w, 0
        frames[i] = {"corridor": st, "crop_xyxy": [x0, y0, x1, h]}
    res[seq] = {"image_wh": [w, h], "profile": {k: getattr(prof, k) for k in prof.__dataclass_fields__}, "frames": frames}
    src = [f["corridor"]["source"] for f in frames.values()]
    area = np.mean([(f["crop_xyxy"][2] - f["crop_xyxy"][0]) * (f["crop_xyxy"][3] - f["crop_xyxy"][1]) / (w * h) for f in frames.values()])
    print(seq, len(paths), {k: src.count(k) for k in set(src)}, "crop area frac %.2f" % area, flush=True)
OUT.write_text(json.dumps(res), encoding="utf-8")
