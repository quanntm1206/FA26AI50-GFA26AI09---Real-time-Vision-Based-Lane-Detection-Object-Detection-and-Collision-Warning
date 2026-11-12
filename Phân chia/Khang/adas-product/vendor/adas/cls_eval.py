# vendored from ADAS_Pipeline_v1@c0e7743:src/adas/cls_eval.py
"""Class-recognition scoring: match boxes class-agnostically, then ask whether the matched box got the right class."""

import numpy as np


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box of `a` (N,4 xyxy) and `b` (M,4 xyxy) -> (N,M)."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ix = np.clip(
        np.minimum(a[:, None, 2], b[None, :, 2])
        - np.maximum(a[:, None, 0], b[None, :, 0]),
        0,
        None,
    )
    iy = np.clip(
        np.minimum(a[:, None, 3], b[None, :, 3])
        - np.maximum(a[:, None, 1], b[None, :, 1]),
        0,
        None,
    )
    inter = ix * iy
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def frame_confusion(
    gcls, gbox, pcls, pbox, n_cls: int, iou_thr: float = 0.5
) -> np.ndarray:
    """(n_cls+1)x(n_cls+1) counts for one frame. Rows = GT class, columns = predicted class.
    Index n_cls is 'none': row n_cls = predictions matched to no GT (background),
    column n_cls = GT matched by no prediction (miss). One-to-one greedy matching by IoU, class ignored."""
    gcls, pcls = np.asarray(gcls, int), np.asarray(pcls, int)
    gbox = np.asarray(gbox, float).reshape(-1, 4)
    pbox = np.asarray(pbox, float).reshape(-1, 4)
    cm = np.zeros((n_cls + 1, n_cls + 1), np.int64)
    iou = iou_matrix(gbox, pbox)
    gi, pi = np.nonzero(iou >= iou_thr)
    used_g, used_p = set(), set()
    for k in np.argsort(-iou[gi, pi], kind="stable"):
        g, p = int(gi[k]), int(pi[k])
        if g in used_g or p in used_p:
            continue
        used_g.add(g)
        used_p.add(p)
        cm[gcls[g], pcls[p]] += 1
    for g in range(len(gcls)):
        if g not in used_g:
            cm[gcls[g], n_cls] += 1
    for p in range(len(pcls)):
        if p not in used_p:
            cm[n_cls, pcls[p]] += 1
    return cm


def summarize(cm: np.ndarray, names: list) -> dict:
    """Match rate and class accuracy per GT class from a summed confusion matrix."""
    n = len(names)
    core = cm[:n, :n]
    matched = core.sum(1)
    called = core.sum(0)  # matched boxes the model gave each class
    n_gt = cm[:n, :].sum(1)
    per = {}
    for i, c in enumerate(names):
        per[c] = {
            "n_gt": int(n_gt[i]),
            "matched": int(matched[i]),
            "match_rate": float(matched[i] / n_gt[i]) if n_gt[i] else None,
            "class_acc": float(core[i, i] / matched[i]) if matched[i] else None,
            # of the matched boxes the model called `c`, the share that really are `c`
            "pred_purity": float(core[i, i] / called[i]) if called[i] else None,
        }
    accs = [v["class_acc"] for v in per.values() if v["class_acc"] is not None]
    return {
        "per_class": per,
        "class_acc_micro": float(np.trace(core) / matched.sum())
        if matched.sum()
        else None,
        "class_acc_macro": float(np.mean(accs)) if accs else None,
        "match_rate": float(matched.sum() / n_gt.sum()) if n_gt.sum() else None,
        "n_gt": int(n_gt.sum()),
        "n_pred": int(cm[:, :n].sum()),
    }


def top_confusions(cm: np.ndarray, names: list, k: int = 5) -> list:
    """Largest off-diagonal GT->pred counts among matched boxes."""
    n = len(names)
    pairs = [
        (int(cm[i, j]), names[i], names[j])
        for i in range(n)
        for j in range(n)
        if i != j and cm[i, j]
    ]
    pairs.sort(reverse=True)
    return [
        {
            "gt": g,
            "pred": p,
            "n": c,
            "share_of_gt_matched": float(c / max(1, cm[names.index(g), :n].sum())),
        }
        for c, g, p in pairs[:k]
    ]
