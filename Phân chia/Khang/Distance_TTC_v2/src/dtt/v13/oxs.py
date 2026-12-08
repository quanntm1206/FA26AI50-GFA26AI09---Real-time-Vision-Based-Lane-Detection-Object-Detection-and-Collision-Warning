"""OX-S: per-object log motion-in-depth from two crops by explicit SCALE MATCHING (idea of Deep Scale, Shi et al. 2023,
arXiv 2309.01539: compare the target with the reference resampled at a set of candidate scales and classify over scale bins;
no code taken from that repository). Replaces OX-M (feature concat + regression), which did not transfer KITTI -> nuScenes.

Crops (train = inference):
  later  crop: window W = later box * (1 + pad), centred on the later box, resized to S_L x S_L;
  earlier crop: window E * W (same pixel size W measured in the later frame), centred on the EARLIER box, resized to S_E = E * S_L.
Target lt = log tau_k = log(Z_later / Z_earlier) (negative = approaching). The object region of the later window corresponds to a
window of size W * exp(lt) in the earlier frame, i.e. a fraction exp(lt) / E of the earlier crop.

Network: shared timm encoder (stride-8 features) -> 1x1 projection; the earlier feature map is resampled (grid_sample, bilinear) at
every candidate scale (bins) and 3x3 sub-cell shifts to the later feature-map size; cosine correlation averaged over space, max over
shifts -> one score per bin; a small MLP turns the scores (+ pooled appearance) into bin logits and log sigma.
Output: mu = softmax-weighted bin centre (soft-argmax), log sigma. Loss: soft-label cross-entropy + Laplace NLL on mu."""

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

DEFAULT = dict(
    s_later=64,  # later crop side (px)
    expand=1.5,  # earlier window / later window
    lt_min=-0.40,
    lt_max=0.20,
    n_bins=31,  # bin step 0.02 in log tau
    shift=1,  # +-1 feature cell of sub-window shift search
    level=2,  # timm features_only index (MobileNetV4-Conv-S: stride 8, 64 ch)
    proj=64,
    label_sigma=1.0,  # soft label: Gaussian over bins, sigma in bins
    w_nll=0.5,  # weight of the Laplace NLL term
)


def bin_centres(p=DEFAULT) -> np.ndarray:
    return np.linspace(p["lt_min"], p["lt_max"], p["n_bins"])


def s_earlier(p=DEFAULT) -> int:
    return int(round(p["s_later"] * p["expand"]))


# ------------------------------------------------------------------ crops
def _crop(img, cx, cy, w, h, S):
    sx, sy = w / S, h / S
    M = np.array(
        [[sx, 0, cx - w / 2 + 0.5 * sx - 0.5], [0, sy, cy - h / 2 + 0.5 * sy - 0.5]],
        np.float32,
    )
    return cv2.warpAffine(
        img,
        M,
        (S, S),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def pair_crops(img_e, img_l, box_e, box_l, pad, p=DEFAULT):
    """(earlier crop S_E x S_E, later crop S_L x S_L), RGB uint8. Window size from the LATER box."""
    w = (box_l[2] - box_l[0]) * (1 + pad)
    h = (box_l[3] - box_l[1]) * (1 + pad)
    E = p["expand"]
    ce = (0.5 * (box_e[0] + box_e[2]), 0.5 * (box_e[1] + box_e[3]))
    cl = (0.5 * (box_l[0] + box_l[2]), 0.5 * (box_l[1] + box_l[3]))
    a = _crop(img_e, ce[0], ce[1], E * w, E * h, s_earlier(p))
    b = _crop(img_l, cl[0], cl[1], w, h, p["s_later"])
    return a, b


def synthetic_crops(img, box, lt, pad, rng, jit_c, jit_s, p=DEFAULT):
    """One real image = the EARLIER frame; the later frame is a virtual zoom by exp(-lt) about the object.
    In image coordinates the later window covers box*(1+pad) (upsampled), the earlier window covers E*exp(-lt)*box*(1+pad)."""
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    w, h = (box[2] - box[0]) * (1 + pad), (box[3] - box[1]) * (1 + pad)
    js = math.exp(rng.normal(0, jit_s))  # later box size noise (detector)
    wl, hl = w * js, h * js
    b = _crop(
        img,
        cx + rng.normal(0, jit_c) * wl,
        cy + rng.normal(0, jit_c) * hl,
        wl,
        hl,
        p["s_later"],
    )
    s = math.exp(-lt) * p["expand"]  # later = earlier zoomed by exp(-lt): later window W -> E*W*exp(-lt) of the image
    a = _crop(
        img,
        cx + rng.normal(0, jit_c) * w,
        cy + rng.normal(0, jit_c) * h,
        s * wl,
        s * hl,
        s_earlier(p),
    )
    return a, b


def augment(a, b, rng):
    """Photometric + resolution + blur + JPEG augmentation, independent per frame (cross-camera robustness)."""
    out = []
    for x in (a, b):
        x = x.astype(np.float32)
        hsv = cv2.cvtColor(
            np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV
        ).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180
        hsv[..., 1] *= rng.uniform(0.7, 1.3)
        hsv[..., 2] *= rng.uniform(0.7, 1.3)
        x = cv2.cvtColor(
            np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB
        ).astype(np.float32)
        S = x.shape[0]
        if rng.random() < 0.4:  # fewer pixels on the object (far / low-res camera)
            f = rng.uniform(0.35, 0.8)
            m = max(8, int(S * f))
            x = cv2.resize(
                cv2.resize(x, (m, m), interpolation=cv2.INTER_AREA),
                (S, S),
                interpolation=cv2.INTER_LINEAR,
            )
        if rng.random() < 0.3:  # motion blur
            k = int(rng.integers(3, 8))
            ker = np.zeros((k, k), np.float32)
            ang = rng.uniform(0, np.pi)
            c = (k - 1) / 2
            for t in np.linspace(-c, c, 2 * k):
                ker[
                    int(round(c + t * np.sin(ang))), int(round(c + t * np.cos(ang)))
                ] = 1
            x = cv2.filter2D(x, -1, ker / ker.sum())
        elif rng.random() < 0.3:  # defocus
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.5))
        x = x + rng.normal(0, rng.uniform(0, 4), x.shape)
        x = np.clip(x, 0, 255).astype(np.uint8)
        if rng.random() < 0.4:
            ok, enc = cv2.imencode(
                ".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 90))]
            )
            x = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
        out.append(x)
    if rng.random() < 0.5:
        out = [cv2.flip(x, 1) for x in out]
    return out


def to_tensor(rgb):
    return (
        torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255.0
    )


# ------------------------------------------------------------------ network
def sampling_grid(n_bins_lt, expand, out_hw, shift, cell):
    """Normalised grid (1, B*Sh*h, w, 2) that resamples the earlier feature map at every (bin, shift) to the later map size.
    cell = one feature cell of the earlier map in normalised units (2 / W_e)."""
    h, w = out_hw
    ys = torch.linspace(-1 + 1 / h, 1 - 1 / h, h)
    xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grids = []
    for lt in n_bins_lt:
        s = math.exp(lt) / expand
        for dy in range(-shift, shift + 1):
            for dx in range(-shift, shift + 1):
                grids.append(torch.stack([gx * s + dx * cell, gy * s + dy * cell], -1))
    g = torch.stack(grids)  # (B*Sh, h, w, 2)
    return g.reshape(1, -1, w, 2)


def interp_matrices(grid, n_sets, out_hw, in_hw):
    """Separable form of grid_sample(bilinear, padding 'border', align_corners=False) for an axis-aligned grid (scale + shift only):
    sampled[k] = Ry[k] @ F @ Rx[k]^T. Returns Ry (K, h, H_in), RxT (K, W_in, w). Same values as grid_sample (tested); MatMul instead of
    GridSample because ONNX Runtime's CPU GridSample is ~40x slower here (v13 export: 22.6 of 25.8 ms per pair)."""
    h, w = out_hw
    H, W = in_hw
    g = grid.reshape(n_sets, h, w, 2)
    gx, gy = g[:, 0, :, 0], g[:, :, 0, 1]  # x depends on (set, column), y on (set, row)

    def mat(c, size):
        ix = (((c + 1) * size - 1) / 2).clamp(0, size - 1)
        i0 = ix.floor()
        w1 = ix - i0
        i0 = i0.long()
        i1 = (i0 + 1).clamp(max=size - 1)
        M = torch.zeros(*c.shape, size)
        M.scatter_add_(-1, i0.unsqueeze(-1), (1 - w1).unsqueeze(-1))
        M.scatter_add_(-1, i1.unsqueeze(-1), w1.unsqueeze(-1))
        return M

    return mat(gy, H), mat(gx, W).transpose(1, 2)


class OXS(nn.Module):
    def __init__(self, backbone: str, p: dict = DEFAULT, pretrained: bool = True):
        super().__init__()
        import timm

        self.p = dict(p)
        self.enc = timm.create_model(
            backbone,
            pretrained=pretrained,
            features_only=True,
            out_indices=(p["level"],),
        )
        c = self.enc.feature_info.channels()[0]
        red = self.enc.feature_info.reduction()[0]
        self.proj = nn.Sequential(
            nn.Conv2d(c, p["proj"], 1, bias=False),
            nn.BatchNorm2d(p["proj"]),
            nn.ReLU(inplace=True),
            nn.Conv2d(p["proj"], p["proj"], 3, padding=1),
        )
        self.hl = p["s_later"] // red
        self.he = s_earlier(p) // red
        self.nb, self.ns = p["n_bins"], (2 * p["shift"] + 1) ** 2
        self.build_sampler()
        self.register_buffer(
            "centres",
            torch.tensor(bin_centres(p), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False
        )
        self.temp = nn.Parameter(torch.tensor(10.0))
        self.head = nn.Sequential(
            nn.Linear(self.nb + p["proj"], 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.nb + 1),
        )

    def build_sampler(self):
        """Sampling grid + its separable MatMul form (buffers, not saved in the state dict)."""
        p = self.p
        g = sampling_grid(
            bin_centres(p), p["expand"], (self.hl, self.hl), p["shift"], 2.0 / self.he
        )
        self.register_buffer("grid", g, persistent=False)
        ry, rxt = interp_matrices(g, self.nb * self.ns, (self.hl, self.hl), (self.he, self.he))
        self.register_buffer("ry", ry, persistent=False)
        self.register_buffer("rxt", rxt, persistent=False)
        # Ry depends on (bin, dy) only and Rx on (bin, dx) only: (bin, dy, dx) order -> unique rows
        S = 2 * p["shift"] + 1
        self.register_buffer("ry_u", ry.reshape(self.nb, S, S, self.hl, self.he)[:, :, 0].reshape(self.nb * S, self.hl, self.he), persistent=False)
        self.register_buffer("rxt_u", rxt.reshape(self.nb, S, S, self.he, self.hl)[:, 0].reshape(self.nb, S, self.he, self.hl), persistent=False)
        self.sampler = "matmul"  # 'grid' = F.grid_sample (identical values, slow in ONNX Runtime CPU)

    def scores(self, e, l):
        fe = self.proj(self.enc((e - self.mean) / self.std)[0])  # (N, C, he, he)
        fl = self.proj(self.enc((l - self.mean) / self.std)[0])  # (N, C, hl, hl)
        n = fe.shape[0]
        with torch.autocast(device_type=fe.device.type, enabled=False):
            fe, fl = fe.float(), fl.float()
            if self.sampler == "grid":
                fs = F.grid_sample(fe, self.grid.expand(n, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=False)
                fs = fs.reshape(n, fe.shape[1], self.nb * self.ns, self.hl, self.hl)
            else:
                S = 2 * self.p["shift"] + 1
                t = torch.matmul(self.ry_u, fe.unsqueeze(2))  # (N, C, nb*S_dy, h, W_e): y-resampling once per (bin, dy)
                t = t.reshape(n, fe.shape[1], self.nb, S, 1, self.hl, self.he)
                fs = torch.matmul(t, self.rxt_u.reshape(1, 1, self.nb, 1, S, self.he, self.hl))  # (N, C, nb, S_dy, S_dx, h, w)
                fs = fs.reshape(n, fe.shape[1], self.nb * self.ns, self.hl, self.hl)
            fs = F.normalize(fs, dim=1)
            fln = F.normalize(fl, dim=1).unsqueeze(2)
            cor = (fs * fln).sum(1).mean((2, 3))  # (N, B*Sh)
            sc = cor.reshape(n, self.nb, self.ns).amax(2)
            return sc, fl.mean((2, 3))

    def forward(self, e, l):
        """e: (N,3,S_E,S_E), l: (N,3,S_L,S_L) float in [0,1] RGB. Returns (N, n_bins + 2): bin logits, mu, log_sigma."""
        sc, app = self.scores(e, l)
        with torch.autocast(device_type=sc.device.type, enabled=False):
            o = self.head(torch.cat([sc, app], 1))
            logits = sc * self.temp + o[:, : self.nb]
            mu = (torch.softmax(logits, 1) * self.centres).sum(1, keepdim=True)
            ls = o[:, self.nb :].clamp(-7.0, 2.0)
            return torch.cat([logits, mu, ls], 1)


def soft_labels(y, centres, sigma_bins):
    step = float(centres[1] - centres[0])
    d = (y[:, None] - centres[None, :]) / (sigma_bins * step)
    t = torch.exp(-0.5 * d * d)
    return t / t.sum(1, keepdim=True).clamp_min(1e-12)


def loss_fn(out, y, centres, p=DEFAULT):
    nb = len(centres)
    logits, mu, ls = out[:, :nb], out[:, nb], out[:, nb + 1]
    yc = y.clamp(float(centres[0]), float(centres[-1]))
    ce = (
        -(soft_labels(yc, centres, p["label_sigma"]) * F.log_softmax(logits, 1))
        .sum(1)
        .mean()
    )
    nll = (torch.abs(y - mu) * torch.exp(-ls) + ls).mean()
    return ce + p["w_nll"] * nll
