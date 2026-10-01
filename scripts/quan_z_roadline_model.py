"""Small RGB-only U-Net for the simulator RoadLine proposal pilot."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = DoubleConv(3, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)
        self.bottleneck = DoubleConv(64, 128)
        self.dec3 = DoubleConv(128 + 64, 64)
        self.dec2 = DoubleConv(64 + 32, 32)
        self.dec1 = DoubleConv(32 + 16, 16)
        self.output = nn.Conv2d(16, 1, 1)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        a = self.enc1(rgb)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.enc3(F.max_pool2d(b, 2))
        d = self.bottleneck(F.max_pool2d(c, 2))
        x = self.dec3(torch.cat((F.interpolate(d, size=c.shape[-2:], mode="bilinear",
                                                     align_corners=False), c), dim=1))
        x = self.dec2(torch.cat((F.interpolate(x, size=b.shape[-2:], mode="bilinear",
                                                     align_corners=False), b), dim=1))
        x = self.dec1(torch.cat((F.interpolate(x, size=a.shape[-2:], mode="bilinear",
                                                     align_corners=False), a), dim=1))
        return self.output(x)
