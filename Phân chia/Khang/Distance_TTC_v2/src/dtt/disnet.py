"""DisNet (Haseeb 2018): a small MLP that maps box size + class mean dimensions to distance.

Features: [1/h_rel, 1/w_rel, 1/diag_rel, H_c, W_c, L_c]
  h_rel, w_rel, diag_rel = box height / width / diagonal divided by the image height / width / diagonal
  H_c, W_c, L_c          = mean 3D height, width, length (m) of the object's class, measured on TRAIN only
"""

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from .metrics import bin_labels


def class_mean_dims(train_objects: pd.DataFrame, classes) -> dict:
    """class -> (H, W, L) mean label dimensions on TRAIN objects."""
    sub = train_objects[train_objects.type.isin(classes)]
    g = sub.groupby("type")[["dim_h", "dim_w", "dim_l"]].mean()
    return {c: tuple(g.loc[c]) for c in g.index}


def make_features(
    box_x1, box_y1, box_x2, box_y2, img_w, img_h, classes, dims: dict
) -> np.ndarray:
    """(N,6) feature matrix. All inputs are arrays of length N (classes: array of class names)."""
    bw, bh = (
        np.asarray(box_x2) - np.asarray(box_x1),
        np.asarray(box_y2) - np.asarray(box_y1),
    )
    img_w, img_h = np.asarray(img_w, float), np.asarray(img_h, float)
    h_rel, w_rel = bh / img_h, bw / img_w
    diag_rel = np.sqrt(bw**2 + bh**2) / np.sqrt(img_w**2 + img_h**2)
    hwl = np.array([dims[c] for c in classes], float)
    return np.column_stack([1 / h_rel, 1 / w_rel, 1 / diag_rel, hwl]).astype(np.float32)


# ---------- imbalance handling: weight = 1 / sqrt(freq of the (class, distance-bin) cell) ----------
def cell_keys(classes, z, edges) -> np.ndarray:
    return np.array([f"{c}|{b}" for c, b in zip(classes, bin_labels(z, edges))])


def sample_weights(classes, z, edges):
    """Per-sample weights (mean 1) and the share of the data each cell has before / after weighting."""
    keys = cell_keys(classes, z, edges)
    cells, inv, freq = np.unique(keys, return_inverse=True, return_counts=True)
    w = 1.0 / np.sqrt(freq[inv])
    w = w / w.mean()
    before = freq / freq.sum()
    after = np.bincount(inv, weights=w) / w.sum()
    shares = {
        c: dict(n=int(f), share_before=float(b), share_after=float(a))
        for c, f, b, a in zip(cells, freq, before, after)
    }
    return w.astype(np.float32), shares


# ---------- model ----------
class DisNet(nn.Module):
    def __init__(self, n_in=6, hidden=(100, 100, 100)):
        super().__init__()
        layers, last = [], n_in
        for h in hidden:
            layers += [nn.Linear(last, h), nn.SELU()]
            last = h
        layers.append(nn.Linear(last, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _abs_rel_t(pred, gt):
    return float(torch.mean(torch.abs(pred - gt) / gt))


def train_disnet(x_tr, z_tr, w_tr, x_ho, z_ho, cfg: dict, seed: int):
    """Train with Adam on weighted MSE; stop when holdout AbsRel has not improved for `patience` epochs.
    Returns (model_with_best_weights, normaliser (mean, std), history list)."""
    c = cfg["disnet"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean, std = x_tr.mean(0), x_tr.std(0) + 1e-6
    xt, zt, wt = (
        torch.tensor((x_tr - mean) / std),
        torch.tensor(z_tr, dtype=torch.float32),
        torch.tensor(w_tr),
    )
    xh, zh = torch.tensor((x_ho - mean) / std), torch.tensor(z_ho, dtype=torch.float32)
    model = DisNet(x_tr.shape[1], c["hidden"])
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
    gen = torch.Generator().manual_seed(seed)
    best, best_state, since, history = float("inf"), None, 0, []
    for epoch in range(c["epochs"]):
        model.train()
        order = torch.randperm(len(xt), generator=gen)
        for s in range(0, len(xt), c["batch"]):
            idx = order[s : s + c["batch"]]
            loss = torch.mean(wt[idx] * (model(xt[idx]) - zt[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            ar = _abs_rel_t(model(xh), zh)
        history.append(ar)
        if ar < best:
            best, best_state, since = ar, copy.deepcopy(model.state_dict()), 0
        else:
            since += 1
            if since >= c["patience"]:
                break
    model.load_state_dict(best_state)
    return model, (mean, std), history


def predict(model, norm, x) -> np.ndarray:
    mean, std = norm
    model.eval()
    with torch.no_grad():
        return model(torch.tensor((x - mean) / std)).numpy().astype(float)
