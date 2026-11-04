"""CLRNet training variants of docs/reports/lane/lane_curve_protocol_v1.json, applied as runtime patches (external/ untouched).

C1 laneiou: LineIoU -> LaneIoU (Honda & Uchida, CLRerNet, WACV 2024). The half width of each row becomes
  length * sqrt(dx^2 + dy^2) / dy, dx = x[i+1] - x[i-1] (px), dy = 2 * img_h / n_strips, so a tilted / curved segment
  gets the width of the lane measured perpendicular to it. Port of LaneIoULoss._calc_lane_width / LaneIoUCost from
  github.com/hirotomusiker/clrernet (Apache-2.0), adapted to CLRNet's pixel units (x in [0, img_w), 72 rows over img_h);
  prediction widths are detached as in CLRerNet; target rows next to invalid points (|dx| > 1e4) use dx = 0. The base
  radius stays CLRNet's length=15 in both the loss and the assignment (only the IoU definition changes).
C2 curve RFS: train images whose C0 curve score >= the C0 threshold (top 10 % of train) are repeated r times,
  r = max(1, sqrt(t / f)) with f = 0.10, t = 0.40 -> r = 2 (LVIS repeat factor sampling, integer, deterministic).

Select with CLRNET_VARIANT=laneiou|rfs|laneiou_rfs; CLRNET_CURVE_SCORES=<train_curve_scores.json>, CLRNET_CURVE_THR=<px>.
"""
from __future__ import annotations

import json
import math
import os

import torch

LENGTH = 15
MAX_DX = 1e4


def _widths(x: torch.Tensor, img_h: float, length: float, detach: bool) -> torch.Tensor:
    """Per-row half widths [N, R] from row x coordinates [N, R] (px)."""
    n_strips = x.shape[-1] - 1
    dy = img_h / n_strips * 2
    xx = x.detach() if detach else x
    dx = xx[..., 2:] - xx[..., :-2]
    dx = torch.where(dx.abs() > MAX_DX, torch.zeros_like(dx), dx)
    w = length * torch.sqrt(dx * dx + dy * dy) / dy
    return torch.cat([w[..., :1], w, w[..., -1:]], dim=-1)


def lane_iou(pred, target, img_w, length=LENGTH, aligned=True, img_h=320):
    """Drop-in for clrnet line_iou(pred, target, img_w, length, aligned) with LaneIoU widths."""
    pw = _widths(pred, img_h, length, detach=True)
    tw = _widths(target, img_h, length, detach=True)
    px1, px2 = pred - pw, pred + pw
    tx1, tx2 = target - tw, target + tw
    if aligned:
        invalid_mask = target
        ovr = torch.min(px2, tx2) - torch.max(px1, tx1)
        union = torch.max(px2, tx2) - torch.min(px1, tx1)
    else:
        num_pred = pred.shape[0]
        invalid_mask = target.repeat(num_pred, 1, 1)
        ovr = torch.min(px2[:, None, :], tx2[None, ...]) - torch.max(px1[:, None, :], tx1[None, ...])
        union = torch.max(px2[:, None, :], tx2[None, ...]) - torch.min(px1[:, None, :], tx1[None, ...])
    invalid = (invalid_mask < 0) | (invalid_mask >= img_w)
    ovr = ovr.masked_fill(invalid, 0.0)
    union = union.masked_fill(invalid, 0.0)
    return ovr.sum(dim=-1) / (union.sum(dim=-1) + 1e-9)


def lane_iou_loss(pred, target, img_w, length=LENGTH):
    return (1 - lane_iou(pred, target, img_w, length)).mean()


RFS_F, RFS_T = 0.10, 0.40


def rfs_repeat(score: float, thr: float) -> int:
    return int(math.floor(max(1.0, math.sqrt(RFS_T / RFS_F)))) if score >= thr else 1


def install(variant: str) -> None:
    """Patch the imported clrnet modules (call after clrnet is importable, before training starts)."""
    parts = set(variant.split("_"))
    if "laneiou" in parts:
        import clrnet.models.losses.lineiou_loss as L
        import clrnet.models.heads.clr_head as H
        import clrnet.models.utils.dynamic_assign as A
        L.line_iou, L.liou_loss = lane_iou, lane_iou_loss
        H.liou_loss = lane_iou_loss
        A.line_iou = lane_iou
    if "rfs" in parts:
        import clrnet.datasets.culane as C
        scores = json.loads(open(os.environ["CLRNET_CURVE_SCORES"]).read())
        thr = float(os.environ["CLRNET_CURVE_THR"])
        orig = C.CULane.load_annotations

        def load_annotations(self):
            orig(self)
            if self.split != "train":
                return
            out = []
            for info in self.data_infos:
                out.extend([info] * rfs_repeat(scores.get("/" + info["img_name"], 0.0), thr))
            self.logger.info(f"curve RFS: {len(self.data_infos)} -> {len(out)} train samples (thr {thr:.3f} px)")
            self.data_infos = out

        C.CULane.load_annotations = load_annotations
