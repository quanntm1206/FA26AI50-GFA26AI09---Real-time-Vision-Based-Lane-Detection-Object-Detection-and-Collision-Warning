"""Small RGB-only U-Net with background/left/right logits."""

from __future__ import annotations

from torch import nn

from scripts.quan_z_roadline_model import SmallUNet


class SmallUNetSide(SmallUNet):
    def __init__(self) -> None:
        super().__init__()
        self.output = nn.Conv2d(16, 3, 1)
