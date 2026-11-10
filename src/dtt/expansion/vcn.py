"""P3: Yang & Ramanan 2020 (VCN + optical expansion, github.com/gengshan-y/expansion, MIT). Runs in .venv_ttc.
Same preprocessing as the repo's submission.py (resize to a multiple of 64, BGR->RGB/255 - mean, per-size reg/warp
modules); returns log motion-in-depth log(Z_t1 / Z_t0) at frame-t0 pixels, original resolution."""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn


class VCNExpansion:
    def __init__(self, repo: Path, weights: Path, maxdisp=512, fac=2.0, testres=1.0):
        sys.path.insert(0, str(repo))
        from models.VCN_exp import VCN  # noqa: E402

        self.repo, self.fac, self.testres, self.maxdisp = (
            Path(repo),
            fac,
            testres,
            maxdisp,
        )
        self._shape = None
        self.model = nn.DataParallel(
            VCN(
                [1, 1280, 384],
                md=[int(4 * (maxdisp / 256)), 4, 4, 4, 4],
                fac=fac,
                exp_unc="robust" in str(weights),
            ),
            device_ids=[0],
        ).cuda()
        ck = torch.load(str(weights), map_location="cuda", weights_only=False)
        self.mean_l, self.mean_r = ck["mean_L"], ck["mean_R"]
        self.model.load_state_dict(ck["state_dict"], strict=False)
        self.model.eval()

    def _resize_modules(self, w, h):
        from models.VCN_exp import WarpModule, flow_reg

        m = self.model.module
        for i in range(len(m.reg_modules)):
            ref = getattr(m, "flow_reg%d" % 2 ** (6 - i))
            m.reg_modules[i] = flow_reg(
                [1, w // 2 ** (6 - i), h // 2 ** (6 - i)],
                ent=ref.ent,
                maxdisp=ref.md,
                fac=ref.fac,
            ).cuda()
        for i in range(len(m.warp_modules)):
            m.warp_modules[i] = WarpModule(
                [1, w // 2 ** (6 - i), h // 2 ** (6 - i)]
            ).cuda()
        self._shape = (w, h)

    @torch.no_grad()
    def __call__(self, bgr0, bgr1):
        H, W = bgr0.shape[:2]
        mh, mw = (
            int(np.ceil(H * self.testres / 64) * 64),
            int(np.ceil(W * self.testres / 64) * 64),
        )
        if self._shape != (mw, mh):
            self._resize_modules(mw, mh)
        ims = []
        for im, mean in ((bgr0, self.mean_l), (bgr1, self.mean_r)):
            x = (
                cv2.resize(im[:, :, ::-1], (mw, mh))[:, :, ::-1].copy() / 255.0
                - np.asarray(mean).mean(0)[None, None, :]
            )
            ims.append(
                torch.from_numpy(np.transpose(x, [2, 0, 1])[None]).float().cuda()
            )
        flow, occ, logmid, logexp = self.model(torch.cat(ims, 0))
        return cv2.resize(
            logmid.cpu().numpy(), (W, H), interpolation=cv2.INTER_LINEAR
        ).astype(np.float32)
