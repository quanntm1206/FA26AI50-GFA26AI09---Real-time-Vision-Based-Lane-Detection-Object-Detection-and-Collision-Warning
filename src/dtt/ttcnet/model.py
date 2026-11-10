"""OX-M model: a shared timm backbone encodes the crop of the EARLIER and the LATER frame (same window size); per pyramid
level the two feature maps are fused as [a, b, a*b, b-a] -> 2x conv -> global average; an MLP outputs
(mu, log sigma) of log tau = log(Z_later / Z_earlier) (negative when approaching). Loss: Laplace NLL."""

import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class ScaleNet(nn.Module):
    def __init__(
        self, backbone: str, pretrained: bool = True, levels=(2, 3), width: int = 96
    ):
        super().__init__()
        import timm

        self.enc = timm.create_model(
            backbone, pretrained=pretrained, features_only=True, out_indices=levels
        )
        chs = self.enc.feature_info.channels()
        self.fuse = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(4 * c, width, 1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
            )
            for c in chs
        )
        self.head = nn.Sequential(
            nn.Linear(width * len(chs), 128), nn.ReLU(inplace=True), nn.Linear(128, 2)
        )
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, a, b):
        """a, b: (N, 3, S, S) float in [0, 1], RGB. Returns (N, 2): mu, log_sigma."""
        n = a.shape[0]
        f = self.enc((torch.cat([a, b]) - self.mean) / self.std)
        pooled = []
        # fusion in fp32 on channel-normalised features: the raw product a*b overflowed fp16 (NaN BatchNorm stats)
        with torch.autocast(device_type=a.device.type, enabled=False):
            for fl, fuse in zip(f, self.fuse):
                fl = F.normalize(fl.float(), dim=1)
                fa, fb = fl[:n], fl[n:]
                pooled.append(
                    fuse(torch.cat([fa, fb, fa * fb, fb - fa], 1)).mean((2, 3))
                )
            out = self.head(torch.cat(pooled, 1))
            return torch.stack(
                [out[:, 0] * 0.1, out[:, 1].clamp(-7.0, 2.0)], 1
            )  # mu scaled: log tau is ~0.1


def laplace_nll(out, y):
    mu, ls = out[:, 0], out[:, 1]
    return (torch.abs(y - mu) * torch.exp(-ls) + ls).mean()
