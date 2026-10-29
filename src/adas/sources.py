"""Frame sources: KITTI Tracking sequence (native size, 10 Hz) or video subsampled to the processing rate."""

from pathlib import Path

import numpy as np


def read_p2(calib_file) -> np.ndarray:
    for line in Path(calib_file).read_text().splitlines():
        if line.startswith("P2:"):
            return np.array(line.split()[1:], float).reshape(3, 4)
    raise ValueError(f"no P2 in {calib_file}")


def kitti_source(cfg, seq: str, max_frames=None) -> dict:
    import cv2

    from .lane import kitti_profile

    root = Path(cfg["paths"]["kitti_tracking"])
    files = sorted((root / "image_02" / seq).glob("*.png"))[:max_frames]
    h, w = cv2.imread(str(files[0])).shape[:2]
    dt_ns = int(1e9 / cfg["ttc"]["fps"])

    def frames():
        for p in files:
            yield cv2.imread(str(p)), int(p.stem) * dt_ns

    return {
        "frames": frames(),
        "width": w,
        "height": h,
        "n": len(files),
        "profile": kitti_profile(cfg, read_p2(root / "calib" / f"{seq}.txt"), w, h),
        "frame_ids": [int(p.stem) for p in files],
    }


def video_source(
    path, camera_json, fps_out: float, frame_size, minutes=None, max_frames=None, start_s: float = 0.0
) -> dict:
    """Every k-th frame so that the rate is ~fps_out (A73 30 fps -> every 3rd, as the lane runner)."""
    import cv2

    W, H = map(int, frame_size)

    def frames():
        cap = cv2.VideoCapture(str(path))
        if start_s:
            cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
        step = max(1, int(round((cap.get(cv2.CAP_PROP_FPS) or 30.0) / fps_out)))
        t_max = start_s + minutes * 60.0 if minutes else float("inf")
        i = n = 0
        while True:
            ok, bgr = cap.read()
            t_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not ok or t_s > t_max or (max_frames and n >= max_frames):
                break
            if i % step == 0:
                n += 1
                yield (
                    cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA),
                    int(t_s * 1e9),
                )
            i += 1
        cap.release()

    return {"frames": frames(), "width": W, "height": H, "profile": str(camera_json)}
