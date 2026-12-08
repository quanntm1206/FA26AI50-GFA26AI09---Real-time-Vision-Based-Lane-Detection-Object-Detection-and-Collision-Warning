"""v11 step 2: per-object residual head. Predicts r = log(GT / Z_FUc) (and a log-sigma) from the box crop + box geometry, so that
FUc+R = Z_FUc * exp(r_hat). Everything here is pure / deterministic given its inputs; fitting data is TRAIN only (the callers decide).

Geometry vector (runtime-computable from the box and the camera alone; NO label field such as KITTI truncation/occlusion):
  0 log(h/fy)  1 log(w/fx)  2 (xc-cx)/fx  3 (y1-cy)/fy  4 (y2-cy)/fy  5 log(w/h)  6..9 touches left/right/top/bottom border of the image
  10..15 class one-hot (CLASSES)  16 log Z_FUc
"""

import numpy as np

CLASSES = ["Car", "Van", "Truck", "Tram", "Pedestrian", "Cyclist"]
GEOM_DIM = 10 + len(CLASSES) + 1
R_CLIP = 2.0  # B5: |r| is clipped to this for training targets only (log-ratio 2.0 = factor 7.4)
BORDER_TOL_PX = (
    2.0  # box edge within this many px of the image edge counts as touching the border
)
CTX = 0.15  # context padding of the crop, fraction of box w/h on every side
CROP_STORE = (
    128  # B5: crops are cached at this size; smaller inputs are resized from it
)
LOGSIG_MIN, LOGSIG_MAX = -4.0, 2.0


def touches_border(x1, y1, x2, y2, img_w, img_h, tol=BORDER_TOL_PX) -> np.ndarray:
    """(N,4) bool: left, right, top, bottom edge of the BOX touches the image border (runtime-computable, no labels)."""
    x1, y1, x2, y2, W, H = (
        np.asarray(v, float) for v in (x1, y1, x2, y2, img_w, img_h)
    )
    return np.stack([x1 <= tol, x2 >= W - tol, y1 <= tol, y2 >= H - tol], axis=1)


def geom_vector(x1, y1, x2, y2, cls, fx, fy, cx, cy, img_w, img_h, z_fuc) -> np.ndarray:
    """(N, GEOM_DIM) float32 geometry features of boxes (see module docstring)."""
    x1, y1, x2, y2, fx, fy, cx, cy, z = (
        np.asarray(v, float) for v in (x1, y1, x2, y2, fx, fy, cx, cy, z_fuc)
    )
    w, h = np.maximum(x2 - x1, 1.0), np.maximum(y2 - y1, 1.0)
    onehot = (np.asarray(cls)[:, None] == np.array(CLASSES)[None, :]).astype(float)
    g = np.column_stack(
        [
            np.log(h / fy),
            np.log(w / fx),
            ((x1 + x2) / 2 - cx) / fx,
            (y1 - cy) / fy,
            (y2 - cy) / fy,
            np.log(w / h),
            touches_border(x1, y1, x2, y2, img_w, img_h).astype(float),
            onehot,
            np.log(z),
        ]
    )
    assert g.shape[1] == GEOM_DIM
    return g.astype(np.float32)


def build_target(gt, z_fuc, clip=R_CLIP) -> np.ndarray:
    """Training target r = log(GT / Z_FUc), clipped to +-clip."""
    return np.clip(
        np.log(np.asarray(gt, float) / np.asarray(z_fuc, float)), -clip, clip
    )


def apply_residual(z_fuc, r_hat) -> np.ndarray:
    """FUc+R: Z = Z_FUc * exp(r_hat)."""
    return np.asarray(z_fuc, float) * np.exp(np.asarray(r_hat, float))


def fuse_log_obj(log_z, sigma) -> np.ndarray:
    """Inverse-variance fusion of K estimates per object in log space with PER-OBJECT sigmas (log-space std).
    log_z, sigma: (K,N) arrays; NaN or non-positive sigma = estimate missing. Returns the fused Z (N,) (NaN when nothing usable)."""
    lz, s = np.asarray(log_z, float), np.asarray(sigma, float)
    ok = np.isfinite(lz) & np.isfinite(s) & (s > 0)
    w = np.where(ok, 1.0 / np.where(ok, s, 1.0) ** 2, 0.0)
    den = w.sum(0)
    return np.where(
        den > 0,
        np.exp((w * np.where(ok, lz, 0.0)).sum(0) / np.where(den > 0, den, 1.0)),
        np.nan,
    )


def jitter_boxes(box, img_w, img_h, rng, sigma=0.06) -> np.ndarray:
    """(N,4) boxes with each edge shifted by N(0, sigma * box side), clipped to the image, kept >= 4 px wide/high."""
    b = np.asarray(box, float).copy()
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    n = rng.normal(0.0, sigma, size=b.shape)
    b[:, [0, 2]] += n[:, [0, 2]] * w[:, None]
    b[:, [1, 3]] += n[:, [1, 3]] * h[:, None]
    W, H = np.asarray(img_w, float), np.asarray(img_h, float)
    b[:, 0], b[:, 2] = np.clip(b[:, 0], 0, W - 5), np.clip(b[:, 2], 5, W)
    b[:, 1], b[:, 3] = np.clip(b[:, 1], 0, H - 5), np.clip(b[:, 3], 5, H)
    b[:, 2] = np.maximum(b[:, 2], b[:, 0] + 4)
    b[:, 3] = np.maximum(b[:, 3], b[:, 1] + 4)
    return b


def crop_box(img_rgb: np.ndarray, box, size=CROP_STORE, ctx=CTX) -> np.ndarray:
    """Context-padded square-resized (squashed) uint8 crop (size,size,3) of a box from an RGB image; clipped to the image."""
    import cv2

    H, W = img_rgb.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    a, b = int(max(0, np.floor(x1 - ctx * w))), int(max(0, np.floor(y1 - ctx * h)))
    c, d = int(min(W, np.ceil(x2 + ctx * w))), int(min(H, np.ceil(y2 + ctx * h)))
    c, d = max(c, a + 2), max(d, b + 2)
    return cv2.resize(img_rgb[b:d, a:c], (size, size), interpolation=cv2.INTER_AREA)


def cluster_folds(clusters, k: int, seed: int) -> np.ndarray:
    """Fold id (0..k-1) per row; whole clusters go to one fold, assigned greedily (random order, largest first within a random
    permutation tie-break) to the currently lightest fold so fold sizes (row counts) stay balanced."""
    clusters = np.asarray(clusters)
    ids, inv, counts = np.unique(clusters, return_inverse=True, return_counts=True)
    rng = np.random.RandomState(seed)
    order = np.lexsort((rng.permutation(len(ids)), -counts))
    load, fold_of = np.zeros(k), np.zeros(len(ids), int)
    for c in order:
        f = int(np.argmin(load))
        fold_of[c] = f
        load[f] += counts[c]
    return fold_of[inv]


def nll(mu, log_sigma, target):
    """Gaussian negative log-likelihood (torch tensors), log_sigma clamped to [LOGSIG_MIN, LOGSIG_MAX]; mean over the batch."""
    s = log_sigma.clamp(LOGSIG_MIN, LOGSIG_MAX)
    return (0.5 * (target - mu) ** 2 * (-2 * s).exp() + s).mean()


def make_model(
    use_image: bool,
    g_mean,
    g_std,
    backbone="mobilenetv4_conv_small.e2400_r224_in1k",
    pretrained=True,
    hidden=128,
):
    """torch.nn.Module: forward(img (B,3,S,S) normalised, geom (B,GEOM_DIM) raw) -> (B,2) [r_hat, log_sigma]."""
    import torch
    import torch.nn as nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_image = use_image
            self.register_buffer(
                "g_mean", torch.as_tensor(np.asarray(g_mean), dtype=torch.float32)
            )
            self.register_buffer(
                "g_std", torch.as_tensor(np.asarray(g_std), dtype=torch.float32)
            )
            if use_image:
                import timm

                self.backbone = timm.create_model(
                    backbone, pretrained=pretrained, num_classes=0
                )
                self.g_emb = nn.Sequential(nn.Linear(GEOM_DIM, 64), nn.GELU())
                self.mlp = nn.Sequential(
                    nn.Linear(getattr(self.backbone, 'head_hidden_size', self.backbone.num_features) + 64, hidden),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(hidden, 2),
                )
            else:
                self.mlp = nn.Sequential(
                    nn.Linear(GEOM_DIM, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, 2),
                )
            last = self.mlp[-1]
            nn.init.zeros_(
                last.weight
            )  # start as the identity correction: r_hat = 0, sigma = 0.2
            with torch.no_grad():
                last.bias.copy_(torch.tensor([0.0, float(np.log(0.2))]))

        def forward(self, img, geom):
            g = (geom - self.g_mean) / self.g_std
            if self.use_image:
                f = torch.cat([self.backbone(img), self.g_emb(g)], dim=1)
            else:
                f = g
            return self.mlp(f)

    return Head()
