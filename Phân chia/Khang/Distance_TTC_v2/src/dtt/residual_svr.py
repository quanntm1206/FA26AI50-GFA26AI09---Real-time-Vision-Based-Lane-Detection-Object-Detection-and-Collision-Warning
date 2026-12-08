"""Residual SVR distance models (v4): an RBF support-vector regressor corrects a geometric anchor.

  P0 / P1  paper (Tomas 2023, 4.1): target Z, anchor-free; Z_ts = f*H/h is one of the features
  S1 / S2 / S3  target log(Z / Z_G) with the anchor Z_G of method G (class height + offset); small feature sets

sklearn is imported inside the functions that need it, so `import dtt.residual_svr` works without sklearn and nothing else
in dtt imports this module. A fitted model can be exported to plain numpy (export_numpy / predict_numpy)."""
import time

import numpy as np
import pandas as pd

from .geometry import apply_height_offset, lookup


# ---------- box table: the columns every feature builder needs ----------
def box_table(df: pd.DataFrame, boxes: str) -> pd.DataFrame:
    """boxes='gt': label box + GT class; boxes='yolo': YOLO box + detector class (columns of audit.val_with_yolo)."""
    pre = "" if boxes == "gt" else "y"
    cols = {"x1": "x1", "y1": "y1", "x2": "x2", "y2": "y2"}
    b = pd.DataFrame({k: df[pre + v].to_numpy(float) for k, v in cols.items()})
    for c in ["fx", "fy", "cx", "cy", "img_w", "img_h"]:
        b[c] = df[c].to_numpy(float)
    b["cls"] = (df.type if boxes == "gt" else df.ycls).to_numpy()
    return b


def _basics(b):
    h, w = (b.y2 - b.y1).to_numpy(float), (b.x2 - b.x1).to_numpy(float)
    return h, w, ((b.x1 + b.x2) / 2).to_numpy(float), ((b.y1 + b.y2) / 2).to_numpy(float)


# ---------- feature sets (name -> (kind, builder)) ----------
def _p_features(b, G, classes, n):
    h, w, xc, yc = _basics(b)
    z_ts = b.fy.to_numpy(float) * lookup({c: v[0] for c, v in G.items()}, b.cls) / h      # Z_ts = f*H/h, H = median dim_h per class
    cols = [z_ts, h / b.img_h.to_numpy(float), w / b.img_w.to_numpy(float), w / h, xc / b.img_w.to_numpy(float), yc / b.img_h.to_numpy(float)]
    return np.column_stack(cols[:n])


def _s_features(b, G, classes, level):
    h, w, xc, _ = _basics(b)
    cols = [np.log(h / b.fy.to_numpy(float)), np.log(w / b.fx.to_numpy(float)), w / h]
    if level >= 2:                                                  # one-hot of the (detector) class, column order = config classes
        cols += [(b.cls.to_numpy() == c).astype(float) for c in classes]
    if level >= 3:
        cols += [(xc - b.cx.to_numpy(float)) / b.fx.to_numpy(float), (b.y2.to_numpy(float) - b.cy.to_numpy(float)) / b.fy.to_numpy(float)]
    return np.column_stack(cols)


FEATURES = {
    "P0": ("abs", lambda b, G, cl: _p_features(b, G, cl, 6)),
    "P1": ("abs", lambda b, G, cl: _p_features(b, G, cl, 4)),
    "S1": ("log", lambda b, G, cl: _s_features(b, G, cl, 1)),
    "S2": ("log", lambda b, G, cl: _s_features(b, G, cl, 2)),
    "S3": ("log", lambda b, G, cl: _s_features(b, G, cl, 3)),
}
FEATURE_NAMES = {
    "P0": ["Z_ts", "h/H_img", "w/W_img", "w/h", "xc/W_img", "yc/H_img"],
    "P1": ["Z_ts", "h/H_img", "w/W_img", "w/h"],
    "S1": ["log(h/fy)", "log(w/fx)", "w/h"],
    "S2": ["log(h/fy)", "log(w/fx)", "w/h", "onehot(class) x n_classes"],
    "S3": ["log(h/fy)", "log(w/fx)", "w/h", "onehot(class) x n_classes", "(xc-cx)/fx", "(y2-cy)/fy"],
}


def n_features(name: str, n_classes: int) -> int:
    return {"P0": 6, "P1": 4, "S1": 3, "S2": 3 + n_classes, "S3": 5 + n_classes}[name]


def select_candidate(abs_rel: dict, n_feat: dict, margin: float) -> str:
    """Deterministic CAND rule: lowest AbsRel; but if methods with fewer features are within `margin` of that best value,
    the one with the fewest features wins (ties: lower AbsRel, then name)."""
    best = min(abs_rel.values())
    pool = [m for m, v in abs_rel.items() if v <= best + margin]
    return min(pool, key=lambda m: (n_feat[m], abs_rel[m], m))


class ResidualSVR:
    """fit(boxes, z) / predict(boxes). `G` = {class: (H, d)} from geometry.fit_height_offset (anchor + the H of Z_ts)."""

    def __init__(self, name, G, classes, C, epsilon, gamma="scale", z_floor=1.0):
        self.name, self.G, self.classes = name, G, list(classes)
        self.C, self.epsilon, self.gamma, self.z_floor = C, epsilon, gamma, z_floor
        self.kind = FEATURES[name][0]

    def _xa(self, b):
        X = FEATURES[self.name][1](b, self.G, self.classes)
        anchor = apply_height_offset(b.fy.to_numpy(float), self.G, b.cls, (b.y2 - b.y1).to_numpy(float))
        return X, anchor

    def fit(self, b, z):
        from sklearn.svm import SVR
        X, anchor = self._xa(b)
        z = np.asarray(z, float)
        if self.kind == "log":
            assert (anchor > 0).all(), "anchor distance must stay positive on the fit set"
            y = np.log(z / anchor)
        else:
            y = z
        self.mean, self.scale = X.mean(0), X.std(0)
        self.scale = np.where(self.scale > 0, self.scale, 1.0)               # StandardScaler: constant column -> scale 1
        Xs = (X - self.mean) / self.scale
        gamma = 1.0 / (X.shape[1] * Xs.var()) if self.gamma == "scale" else float(self.gamma)
        self.gamma_ = gamma
        self.svr = SVR(kernel="rbf", C=self.C, epsilon=self.epsilon, gamma=gamma).fit(Xs, y)
        return self

    def raw(self, b):
        X, anchor = self._xa(b)
        return self.svr.predict((X - self.mean) / self.scale), anchor

    def _finish(self, g, anchor):
        z = anchor * np.exp(g) if self.kind == "log" else g
        return np.maximum(z, self.z_floor)                                   # guard: distance stays > 0

    def predict(self, b):
        return self._finish(*self.raw(b))

    def predict_numpy(self, b, params=None):
        X, anchor = self._xa(b)
        return self._finish(predict_numpy(params or export_numpy(self), X), anchor)


# ---------- numpy export (no sklearn needed to predict) ----------
def export_numpy(model: ResidualSVR) -> dict:
    s = model.svr
    return dict(mean=model.mean, scale=model.scale, support_vectors=s.support_vectors_, dual_coef=s.dual_coef_.ravel(),
                intercept=np.array(float(s.intercept_[0])), gamma=np.array(model.gamma_))


def predict_numpy(params: dict, X, chunk: int = 2048) -> np.ndarray:
    """Raw SVR output (log residual or Z) from exported parameters: sum_i dual_i * exp(-gamma*|x - sv_i|^2) + intercept."""
    Xs = (np.atleast_2d(np.asarray(X, float)) - params["mean"]) / params["scale"]
    sv, sv2 = params["support_vectors"], (params["support_vectors"] ** 2).sum(1)
    out = np.empty(len(Xs))
    for s in range(0, len(Xs), chunk):
        x = Xs[s:s + chunk]
        d2 = (x ** 2).sum(1)[:, None] + sv2[None, :] - 2 * x @ sv.T
        out[s:s + chunk] = np.exp(-float(params["gamma"]) * np.maximum(d2, 0)) @ params["dual_coef"] + float(params["intercept"])
    return out


def timing_ms(fn, args_list) -> dict:
    """p50 / p95 wall-clock milliseconds of fn(*args) over a list of argument tuples."""
    t = []
    for a in args_list:
        t0 = time.perf_counter(); fn(*a); t.append((time.perf_counter() - t0) * 1000)
    return dict(p50_ms=float(np.percentile(t, 50)), p95_ms=float(np.percentile(t, 95)), n=len(t))
