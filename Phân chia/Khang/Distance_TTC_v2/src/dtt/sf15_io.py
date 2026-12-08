"""v10: KITTI Scene Flow 2015 reader (training split, 200 scenes) and motion-in-depth (MiD) ground truth.

Motion-in-depth (Yang & Ramanan 2020): tau = Z_t1 / Z_t0 for the same physical point. With disparity d = f*B/Z,
tau = d0 / d1 where d0 = disp_occ_0 (frame 10) and d1 = disp_occ_1 (frame 11 disparity of the point seen at the
frame-10 pixel). MiD error = |log tau_hat - log tau_gt| * 1e4. TTC under constant velocity: TTC = dt / (1 - tau).
Split used by the papers (K-40 / K-160): every 5th scene (0, 5, ..., 195) is validation."""

from pathlib import Path

import cv2
import numpy as np

N_SCENES = 200  # root folder: config v10.sf15_dir
DT = 0.1


def k40_ids():
    return list(range(0, N_SCENES, 5))


def k160_ids():
    return [i for i in range(N_SCENES) if i % 5]


def _png16(path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    return im


def read_disp(path):
    """KITTI 16-bit disparity png -> float32 disparity, 0 = invalid."""
    return _png16(path).astype(np.float32) / 256.0


def read_flow(path):
    """KITTI flow png (BGR as read by OpenCV: B=valid, G=v, R=u) -> (u, v, valid)."""
    im = _png16(path).astype(np.float32)
    u = (im[..., 2] - 2**15) / 64.0
    v = (im[..., 1] - 2**15) / 64.0
    return u, v, im[..., 0] > 0


class SceneFlow15:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.tr = self.root / "training"
        if not (self.tr / "image_2").is_dir():
            raise FileNotFoundError(
                f"KITTI SF2015 training/image_2 not under {self.root}"
            )

    def image(self, i, t=10):
        return cv2.imread(str(self.tr / "image_2" / f"{i:06d}_{t}.png"))

    def image_path(self, i, t=10):
        return self.tr / "image_2" / f"{i:06d}_{t}.png"

    def obj_map(self, i):
        """Per-pixel foreground object index (0 = background) for frame 10."""
        return _png16(self.tr / "obj_map" / f"{i:06d}_10.png").astype(np.int32)

    def logtau_gt(self, i):
        """(log tau, valid mask) at frame-10 pixels; tau = d0 / d1."""
        d0 = read_disp(self.tr / "disp_occ_0" / f"{i:06d}_10.png")
        d1 = read_disp(self.tr / "disp_occ_1" / f"{i:06d}_10.png")
        ok = (d0 > 0) & (d1 > 0)
        lt = np.zeros_like(d0)
        lt[ok] = np.log(d0[ok]) - np.log(d1[ok])
        return lt, ok

    def fx(self, i):
        for line in (
            (self.root / "training" / "calib_cam_to_cam" / f"{i:06d}.txt")
            .read_text()
            .splitlines()
        ):
            if line.startswith("P_rect_02:"):
                return float(line.split()[1])
        raise ValueError(i)


def mid(logtau_hat, logtau_gt):
    """MiD x 1e4 (L1 of log motion-in-depth), elementwise."""
    return np.abs(np.asarray(logtau_hat) - np.asarray(logtau_gt)) * 1e4


def objects(obj_map, min_px=200):
    """Foreground objects of one scene: list of (id, mask, box x1 y1 x2 y2) with at least min_px pixels."""
    out = []
    for k in np.unique(obj_map):
        if k == 0:
            continue
        m = obj_map == k
        if m.sum() < min_px:
            continue
        ys, xs = np.nonzero(m)
        out.append(
            (
                int(k),
                m,
                (
                    float(xs.min()),
                    float(ys.min()),
                    float(xs.max() + 1),
                    float(ys.max() + 1),
                ),
            )
        )
    return out


def tau_to_ttc(logtau, dt=DT):
    """TTC (s) from log tau under constant velocity; inf when not approaching (tau >= 1)."""
    tau = np.exp(np.asarray(logtau, float))
    with np.errstate(divide="ignore"):
        return np.where(tau < 1, dt / (1 - tau), np.inf)
