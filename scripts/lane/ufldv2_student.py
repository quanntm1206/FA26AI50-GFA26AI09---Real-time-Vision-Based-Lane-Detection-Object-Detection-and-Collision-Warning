"""Row-anchor lane student (UFLDv2-style head) for the A73 GPU delegate (task brief stage B, B0/B1).

Input: CLRNet crop (CULane 1640x590, cut 270) resized to 800x320, NCHW BGR/255 (same as clrnet-r18.onnx; teacher
config img_norm is declared but unused). Output: one flat logits tensor [1, N_LANES*N_ROWS*(GRID+2)]:
  loc   [N_LANES, N_ROWS, GRID]  horizontal cell logits per row anchor
  exist [N_LANES, N_ROWS, 2]     lane present at that row
Row anchors = the 72 CLRNet prior rows: y = prior_y * (590 - 270) + 270 (prior_y = 1 - i/71).
Only GPU-delegate-friendly ops: Conv, BN, ReLU, Add, MaxPool, Reshape/Flatten, Gemm. No argmax/softmax inside.
"""
from __future__ import annotations

import os

import torch
from torch import nn
import torchvision

N_LANES = 4
N_ROWS = 72
# Network input size. Default 800x320 (deployed student). UFLD_INPUT_WH=640x256 selects the smaller input (week plan L1); every
# script that imports this module (train / predict / export / QDQ / VAL eval) then uses the same size. Must be multiples of 32.
IMG_W, IMG_H = (int(v) for v in os.environ.get("UFLD_INPUT_WH", "800x320").lower().split("x"))
assert IMG_W % 32 == 0 and IMG_H % 32 == 0, (IMG_W, IMG_H)


def row_anchor_y(n_rows: int = N_ROWS) -> list[float]:
    """CULane pixel rows (590-high image) of the CLRNet priors, bottom (i=0) to top."""
    return [(1.0 - i / (n_rows - 1)) * (590 - 270) + 270 for i in range(n_rows)]


class UfldV2Student(nn.Module):
    def __init__(self, grid: int = 100, hidden: int = 2048, pretrained: bool = False):
        super().__init__()
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.backbone = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.grid = grid
        self.reduce = nn.Conv2d(512, 8, 1)  # 512x10x25 -> 8x10x25 = 2000 (UFLDv2 "pool" 1x1 conv)
        self.fc = nn.Sequential(
            nn.Flatten(), nn.Linear(8 * (IMG_H // 32) * (IMG_W // 32), hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, N_LANES * N_ROWS * (grid + 2)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.reduce(self.backbone(x)))

    def split(self, out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = out.shape[0]
        loc = out[:, : N_LANES * N_ROWS * self.grid].reshape(n, N_LANES, N_ROWS, self.grid)
        exist = out[:, N_LANES * N_ROWS * self.grid:].reshape(n, N_LANES, N_ROWS, 2)
        return loc, exist
