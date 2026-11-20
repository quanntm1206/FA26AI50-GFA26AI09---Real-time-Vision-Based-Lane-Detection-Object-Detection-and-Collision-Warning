"""v13 OX-S: the scale-matching geometry (crops + sampling grid) recovers the zoom of a synthetic pair with a FIXED (untrained)
feature extractor; loss/decode sanity; ONNX export round trip."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
import torch
import torch.nn as nn

from dtt.v13 import oxs


class PoolEnc(nn.Module):
    """Stand-in encoder: stride-8 average pooling of a fixed random 1x1 colour mixing (no learning)."""

    class FI:
        def channels(self):
            return [16]

        def reduction(self):
            return [8]

    feature_info = FI()

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.w = torch.randn(16, 3, 1, 1, generator=g)

    def forward(self, x):
        return [nn.functional.avg_pool2d(nn.functional.conv2d(x, self.w), 8)]


def make_model():
    m = oxs.OXS.__new__(oxs.OXS)
    nn.Module.__init__(m)
    p = dict(oxs.DEFAULT, proj=16)
    m.p = p
    m.enc = PoolEnc()
    m.proj = nn.Identity()
    m.hl, m.he = p["s_later"] // 8, oxs.s_earlier(p) // 8
    m.nb, m.ns = p["n_bins"], (2 * p["shift"] + 1) ** 2
    m.register_buffer("centres", torch.tensor(oxs.bin_centres(p), dtype=torch.float32))
    m.register_buffer("mean", torch.zeros(1, 3, 1, 1))
    m.register_buffer("std", torch.ones(1, 3, 1, 1))
    oxs.OXS.build_sampler(m)
    return m


def texture(seed=3, H=480, W=640):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (H // 16, W // 16, 3)).astype(np.uint8)
    import cv2

    return cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)


@pytest.mark.parametrize("lt", [-0.3, -0.16, -0.06, 0.0, 0.1])
def test_scale_matching_recovers_zoom(lt):
    m = make_model().eval()
    img = texture()
    box = np.array([250.0, 170.0, 390.0, 310.0])
    rng = np.random.default_rng(0)
    a, b = oxs.synthetic_crops(img, box, lt, 0.25, rng, 0.0, 0.0)
    with torch.no_grad():
        sc, _ = m.scores(oxs.to_tensor(a)[None], oxs.to_tensor(b)[None])
    best = float(m.centres[int(sc.argmax())])
    assert abs(best - lt) <= 0.041, (best, lt)


def test_pair_crops_matches_synthetic_convention():
    """A real pair rendered by an exact zoom of the image gives the same crops as the synthetic generator."""
    import cv2

    img = texture(5)
    lt = -0.12
    z = math.exp(-lt)  # later image is the earlier zoomed by z about the object centre
    box_e = np.array([260.0, 180.0, 380.0, 300.0])
    c = np.array([320.0, 240.0])
    M = np.array([[z, 0, c[0] * (1 - z)], [0, z, c[1] * (1 - z)]], np.float32)
    img_l = cv2.warpAffine(
        img,
        M,
        (img.shape[1], img.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    box_l = np.r_[c + (box_e[:2] - c) * z, c + (box_e[2:] - c) * z]
    a, b = oxs.pair_crops(img, img_l, box_e, box_l, 0.25)
    a2, _ = oxs.synthetic_crops(
        img, box_e, lt, 0.25, np.random.default_rng(0), 0.0, 0.0
    )
    assert (
        a.shape == a2.shape and np.abs(a.astype(float) - a2.astype(float)).mean() < 3.0
    )


def test_loss_and_decode():
    c = torch.tensor(oxs.bin_centres(), dtype=torch.float32)
    y = torch.tensor([-0.1, 0.05])
    sl = oxs.soft_labels(y, c, 1.0)
    assert torch.allclose(sl.sum(1), torch.ones(2))
    assert abs(float((sl * c).sum(1)[0]) + 0.1) < 1e-3
    nb = len(c)
    logits = torch.log(sl + 1e-9)
    out = torch.cat(
        [
            logits,
            (torch.softmax(logits, 1) * c).sum(1, keepdim=True),
            torch.zeros(2, 1),
        ],
        1,
    )
    assert torch.isfinite(oxs.loss_fn(out, y, c))


def test_onnx_export_roundtrip(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("timm")
    m = oxs.OXS("mobilenetv4_conv_small.e2400_r224_in1k", pretrained=False).eval()
    e = torch.rand(2, 3, oxs.s_earlier(), oxs.s_earlier())
    l = torch.rand(2, 3, oxs.DEFAULT["s_later"], oxs.DEFAULT["s_later"])
    with torch.no_grad():
        ref = m(e, l).numpy()
    p = tmp_path / "oxs.onnx"
    torch.onnx.export(
        m,
        (e, l),
        str(p),
        input_names=["earlier", "later"],
        output_names=["out"],
        opset_version=17,
        dynamic_axes={"earlier": {0: "n"}, "later": {0: "n"}, "out": {0: "n"}},
        dynamo=False,
    )
    s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    got = s.run(None, {"earlier": e.numpy(), "later": l.numpy()})[0]
    assert np.abs(got - ref).max() < 1e-3


def test_matmul_sampler_equals_grid_sample():
    pytest.importorskip("timm")
    m = oxs.OXS("mobilenetv4_conv_small.e2400_r224_in1k", pretrained=False).eval()
    e = torch.rand(3, 3, oxs.s_earlier(), oxs.s_earlier())
    l = torch.rand(3, 3, oxs.DEFAULT["s_later"], oxs.DEFAULT["s_later"])
    with torch.no_grad():
        m.sampler = "grid"
        a = m(e, l)
        m.sampler = "matmul"
        b = m(e, l)
    assert torch.allclose(a, b, atol=1e-5), float((a - b).abs().max())
