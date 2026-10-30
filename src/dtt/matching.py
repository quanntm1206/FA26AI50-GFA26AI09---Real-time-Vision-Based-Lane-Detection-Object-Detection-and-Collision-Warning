"""One-to-one greedy box matching (same protocol as scripts/04_run_ttc.py): highest IoU first, each box used once."""
import numpy as np


def iou_matrix(a, b) -> np.ndarray:
    """IoU of every box in a (N,4) with every box in b (M,4); boxes are x1,y1,x2,y2."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def greedy_match(gt_boxes, det_boxes, iou_min: float):
    """Returns (det_index_per_gt, iou_per_gt): det index (-1 = unmatched) and the IoU of that pair.
    Pairs are taken in order of decreasing IoU while IoU >= iou_min; a GT or a detection is never used twice."""
    n_gt = len(gt_boxes)
    det_of, iou_of = np.full(n_gt, -1), np.zeros(n_gt)
    if n_gt == 0 or len(det_boxes) == 0:
        return det_of, iou_of
    iou = iou_matrix(gt_boxes, det_boxes)                      # (n_gt, n_det)
    used_g, used_d = set(), set()
    for flat in np.argsort(-iou, axis=None):
        g, d = divmod(int(flat), iou.shape[1])
        if iou[g, d] < iou_min:
            break
        if g in used_g or d in used_d:
            continue
        used_g.add(g); used_d.add(d)
        det_of[g], iou_of[g] = d, iou[g, d]
    return det_of, iou_of
