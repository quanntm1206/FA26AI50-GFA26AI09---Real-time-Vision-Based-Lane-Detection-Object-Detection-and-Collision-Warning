"""v10 OX-M data conventions (no network download: geometry of the crops and GT pairs only)."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.ttcnet.data import crop, pair_crops, smooth_z, tracking_pairs


def _disc(r, W=400, H=300):
    yy, xx = np.mgrid[:H, :W]
    img = np.zeros((H, W, 3), np.uint8)
    img[(xx - W / 2) ** 2 + (yy - H / 2) ** 2 <= r * r] = 255
    return img


def _radius(c):
    return math.sqrt((c[..., 0] > 127).sum() / math.pi)


def test_pair_crops_keep_relative_scale():
    small, big = _disc(30), _disc(36)  # later frame: object 1.2x larger (closer)
    be, bl = (170, 120, 230, 180), (164, 114, 236, 186)
    a, b = pair_crops(small, big, be, bl, pad=0.25, S=128)
    ratio = _radius(b) / _radius(a)
    assert (
        abs(ratio - 1.2) < 0.03
    )  # the window has the later box size in both frames -> scale is preserved


def test_crop_centre_and_size():
    img = _disc(30)
    c = crop(img, 200, 150, 120, 120, 120)
    assert abs(_radius(c) - 30) < 1.0 and c[60, 60, 0] == 255


def test_smooth_z_exact_on_quadratic():
    f = np.arange(20)
    z = 30 - 0.5 * f + 0.01 * f**2
    assert np.allclose(smooth_z(f, z, 3)[3:-3], z[3:-3])


def test_tracking_pairs_logtau_sign():
    n = 12
    lab = pd.DataFrame(
        dict(
            frame=np.arange(n),
            track_id=1,
            type="Car",
            truncated=0.0,
            occluded=0,
            x1=100.0,
            y1=100.0,
            x2=200.0,
            y2=100.0 + 60 + np.arange(n),
            h=1.5,
            w=1.6,
            l=4.0,
            X=0.0,
            Y=1.6,
            Z=30 - np.arange(n) * 1.0,
            ry=0.0,
        )
    )
    p = tracking_pairs(lab, lambda f: f"im{f}.png", [1, 2], 3, 20, ["Car"])
    assert len(p) and (p.logtau < 0).all()  # approaching -> Z later < Z earlier
    row = p[(p.k == 1) & (p.frame == 6)].iloc[0]
    zn = lambda Z: Z - 0.8  # ry = 0 -> nearest face = Z - w/2
    assert abs(row.logtau - math.log(zn(24) / zn(25))) < 1e-9
