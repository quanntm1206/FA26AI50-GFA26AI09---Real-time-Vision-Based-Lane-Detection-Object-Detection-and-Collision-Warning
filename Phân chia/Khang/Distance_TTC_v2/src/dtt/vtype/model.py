"""Classifier helpers: build, metrics (macro-F1, ECE), temperature scaling, crop preprocessing for inference."""

import numpy as np
import torch

from .data import MEAN, STD


def build(name: str, n_classes: int, pretrained: bool = True):
    import timm

    return timm.create_model(name, pretrained=pretrained, num_classes=n_classes)


def macro_f1(y, p, n):
    f1 = []
    for c in range(n):
        tp = np.sum((p == c) & (y == c))
        fp, fn = np.sum((p == c) & (y != c)), np.sum((p != c) & (y == c))
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1)), [float(x) for x in f1]


def confusion(y, p, n):
    m = np.zeros((n, n), int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m.tolist()


def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def fit_temperature(logits, y):
    """Single temperature T minimising NLL of softmax(logits / T) (Guo et al. 2017)."""
    lg, yt = torch.tensor(logits, dtype=torch.float32), torch.tensor(y)
    t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=200)

    def step():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lg / t.exp(), yt)
        loss.backward()
        return loss

    opt.step(step)
    return float(t.exp())


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def preprocess_crops(crops_rgb, size: int) -> np.ndarray:
    """List of HxWx3 uint8 RGB crops -> (N,3,size,size) float32 normalised (same as the eval transform)."""
    import cv2

    out = np.empty((len(crops_rgb), 3, size, size), np.float32)
    m, s = np.array(MEAN, np.float32), np.array(STD, np.float32)
    for i, c in enumerate(crops_rgb):
        r = cv2.resize(
            c,
            (size, size),
            interpolation=cv2.INTER_AREA
            if min(c.shape[:2]) > size
            else cv2.INTER_LINEAR,
        )
        out[i] = ((r.astype(np.float32) / 255.0 - m) / s).transpose(2, 0, 1)
    return out
