"""v12 L2: camera-invariant residual head. Same network as the v11 head (MobileNetV4-S crop backbone + geometry MLP, outputs
[r_hat, log_sigma]), but

  * inputs are normalised by the focal length and the HORIZON of the frame (no raw pixel coordinate, no cy-relative row):
      0 log(h/fy)  1 log(w/fx)  2 (xc-cx)/fx  3 (y1-y_hor)/fy  4 (y2-y_hor)/fy  5 log(w/h)  6..9 touches L/R/T/B (margin of D4)
      10..15 class one-hot  16 log Z_base  17 clip(log(Z_ground / Z_height), +-1) (0 if the ground cue is absent)
      18 ground cue valid  19 horizon from lanes (1) or fallback cy (0)
    y_hor = the horizon row the base rung used (lane VP minus camera bias, else cy); Z_base = the best geometric rung among D2-D4;
  * training-time augmentation of the camera, applied to the boxes / intrinsics before the geometry and the base depth are recomputed
    (the GT depth does not change):
      focal   s ~ logU(s_lo, s_hi): crop / resize about the principal point (fx, fy *= s, boxes scaled about (cx, cy), clipped to the
              image: zoom-in creates new truncations); the crop image is blurred for s < 1 (a zoomed-out camera has fewer pixels / object)
      pitch   dy = U(-p, p) * fy added to every box row while the horizon estimate stays: a horizon (pitch) error
      height  c ~ logU(c_lo, c_hi): camera mounted c x higher -> box shifted by (c-1)(y2 - y_hor) (height unchanged), so the ground cue
              (computed with the nominal camera height) shrinks by 1/c while GT does not
    each with probability p_aug; an augmented box that collapses (< MIN_BOX_PX) is reverted.
Pure numpy except make_model (torch)."""

import numpy as np
import pandas as pd

from ..v11 import head as HD
from . import ladder as LD
from . import truncation as TR

CLASSES = HD.CLASSES
GEOM2_DIM = 10 + len(CLASSES) + 4
MIN_BOX_PX = 4.0
AUG = {
    "none": None,
    "aug": dict(p=0.7, focal=(0.6, 1.5), pitch=0.04, camh=(0.75, 1.25)),
    "aug_strong": dict(p=1.0, focal=(0.5, 1.8), pitch=0.06, camh=(0.65, 1.35)),
}
STRESS = {  # deterministic held-out stress conditions: (focal s, pitch rad, camera height factor)
    "clean": (1.0, 0.0, 1.0),
    "f0.7": (0.7, 0.0, 1.0),
    "f1.4": (1.4, 0.0, 1.0),
    "pitch+2deg": (1.0, 0.035, 1.0),
    "pitch-2deg": (1.0, -0.035, 1.0),
    "h0.8": (1.0, 0.0, 0.8),
    "h1.2": (1.0, 0.0, 1.2),
}
KEYS = ("x1", "y1", "x2", "y2", "fx", "fy", "cx", "cy", "img_w", "img_h", "horizon_row")


def _clip_boxes(a, W, H):
    a["x1"], a["x2"] = np.clip(a["x1"], 0, W), np.clip(a["x2"], 0, W)
    a["y1"], a["y2"] = np.clip(a["y1"], 0, H), np.clip(a["y2"], 0, H)
    return a


def sample_aug(n: int, rng, cfg: dict) -> dict:
    """Random camera change per sample: s (focal), pitch (rad), c (height factor); factors are 1 / 0 where not applied."""
    on = lambda: rng.rand(n) < cfg["p"]  # noqa: E731
    s = np.where(
        on(),
        np.exp(rng.uniform(np.log(cfg["focal"][0]), np.log(cfg["focal"][1]), n)),
        1.0,
    )
    pit = np.where(on(), rng.uniform(-cfg["pitch"], cfg["pitch"], n), 0.0)
    c = np.where(
        on(),
        np.exp(rng.uniform(np.log(cfg["camh"][0]), np.log(cfg["camh"][1]), n)),
        1.0,
    )
    return dict(s=s, pitch=pit, c=c)


def apply_aug(a: dict, aug: dict) -> dict:
    """a: dict of arrays (KEYS); returns a transformed copy (see module docstring). Collapsed boxes are reverted per transform."""
    out = {k: np.asarray(a[k], float).copy() for k in KEYS}
    cls = a.get("cls")
    W, H = out["img_w"], out["img_h"]

    def ok(t):
        return ((t["x2"] - t["x1"]) >= MIN_BOX_PX) & ((t["y2"] - t["y1"]) >= MIN_BOX_PX)

    def commit(new):
        m = ok(new)
        for k in KEYS:
            out[k] = np.where(m, new[k], out[k])

    s = aug["s"]
    new = {k: out[k].copy() for k in KEYS}
    new["x1"], new["x2"] = (
        out["cx"] + s * (out["x1"] - out["cx"]),
        out["cx"] + s * (out["x2"] - out["cx"]),
    )
    new["y1"], new["y2"] = (
        out["cy"] + s * (out["y1"] - out["cy"]),
        out["cy"] + s * (out["y2"] - out["cy"]),
    )
    new["fx"], new["fy"] = out["fx"] * s, out["fy"] * s
    new["horizon_row"] = out["cy"] + s * (
        out["horizon_row"] - out["cy"]
    )  # NaN stays NaN
    commit(_clip_boxes(new, W, H))
    new = {k: out[k].copy() for k in KEYS}
    dy = aug["pitch"] * out["fy"]
    new["y1"], new["y2"] = out["y1"] + dy, out["y2"] + dy
    commit(_clip_boxes(new, W, H))
    new = {k: out[k].copy() for k in KEYS}
    hor = np.where(np.isfinite(out["horizon_row"]), out["horizon_row"], out["cy"])
    sh = (aug["c"] - 1.0) * (out["y2"] - hor)
    new["y1"], new["y2"] = out["y1"] + sh, out["y2"] + sh
    commit(_clip_boxes(new, W, H))
    if cls is not None:
        out["cls"] = np.asarray(cls)
    return out


def to_frame(a: dict) -> pd.DataFrame:
    d = pd.DataFrame({k: np.asarray(a[k], float) for k in KEYS})
    d["cls"] = np.asarray(a["cls"])
    return d


def geom_v12(a: dict, P: dict, mode: str):
    """(geom (N, GEOM2_DIM) float32, Z_base (N,)) of the boxes `a` for base rung `mode` ('D2' | 'D3' | 'D4')."""
    b = to_frame(a)
    z, _, c = LD.mode_depth(b, P, mode)
    src = P.get("d4_horizon", "lane") if mode == "D4" else LD.MODES[mode][0]
    hor = LD.horizon_of(b, P, src)
    fx, fy, cx = b.fx.to_numpy(float), b.fy.to_numpy(float), b.cx.to_numpy(float)
    x1, y1, x2, y2 = (b[k].to_numpy(float) for k in ("x1", "y1", "x2", "y2"))
    w, h = np.maximum(x2 - x1, 1.0), np.maximum(y2 - y1, 1.0)
    margin = P["modes"]["D4"]["d4"]["margin_px"]
    fl = TR.touch_flags(x1, y1, x2, y2, b.img_w, b.img_h, margin)
    onehot = (b.cls.to_numpy()[:, None] == np.array(CLASSES)[None, :]).astype(float)
    ratio = np.log(c["zgp"] / c["zh"])
    gp_ok = np.isfinite(ratio)
    lane = np.isfinite(b.horizon_row.to_numpy(float)) & (src == "lane")
    g = np.column_stack(
        [
            np.log(h / fy),
            np.log(w / fx),
            ((x1 + x2) / 2 - cx) / fx,
            (y1 - hor) / fy,
            (y2 - hor) / fy,
            np.log(w / h),
            fl.astype(float),
            onehot,
            np.log(z),
            np.clip(np.where(gp_ok, ratio, 0.0), -1.0, 1.0),
            gp_ok.astype(float),
            lane.astype(float),
        ]
    )
    assert g.shape[1] == GEOM2_DIM
    return g.astype(np.float32), z


def geom_v11(a: dict, P: dict):
    """L1 reference: the v11 geometry vector (HD.geom_vector, cy-relative) on the D2 base. Returns (geom, Z_base)."""
    b = to_frame(a)
    z = LD.mode_depth(b, P, "D2")[0]
    g = HD.geom_vector(
        b.x1, b.y1, b.x2, b.y2, b.cls, b.fx, b.fy, b.cx, b.cy, b.img_w, b.img_h, z
    )
    return g, z


def make_model(
    geom_dim,
    g_mean,
    g_std,
    backbone="mobilenetv4_conv_small.e2400_r224_in1k",
    pretrained=True,
    hidden=128,
):
    """torch.nn.Module with the architecture of dtt.v11.head.make_model (image + geometry) for an arbitrary geometry width.
    forward(img (B,3,S,S) normalised, geom (B,geom_dim) raw) -> (B,2) [r_hat, log_sigma]; zero-initialised last layer (r = 0, sigma = 0.2)."""
    import timm
    import torch
    import torch.nn as nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_image = True
            self.register_buffer(
                "g_mean", torch.as_tensor(np.asarray(g_mean), dtype=torch.float32)
            )
            self.register_buffer(
                "g_std", torch.as_tensor(np.asarray(g_std), dtype=torch.float32)
            )
            self.backbone = timm.create_model(
                backbone, pretrained=pretrained, num_classes=0
            )
            self.g_emb = nn.Sequential(nn.Linear(geom_dim, 64), nn.GELU())
            nf = getattr(self.backbone, "head_hidden_size", self.backbone.num_features)
            self.mlp = nn.Sequential(
                nn.Linear(nf + 64, hidden),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden, 2),
            )
            nn.init.zeros_(self.mlp[-1].weight)
            with torch.no_grad():
                self.mlp[-1].bias.copy_(torch.tensor([0.0, float(np.log(0.2))]))

        def forward(self, img, geom):
            g = (geom - self.g_mean) / self.g_std
            return self.mlp(torch.cat([self.backbone(img), self.g_emb(g)], dim=1))

    return Head()
