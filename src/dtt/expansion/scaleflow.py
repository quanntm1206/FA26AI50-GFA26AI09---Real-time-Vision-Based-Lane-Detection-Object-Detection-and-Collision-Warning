"""P4 / OX-P: ScaleFlow++ (Ling & Sun, github.com/HanLingsgjk/CSCV, BSD-3). Runs in .venv_ttc.
Same call as the repo's dc_flow_eval.validate_kitti: RGB 0-255, InputPadder(mode='kitti', sp=16), iters=12, output
`dchange` = depth-change ratio; the repo scores |log dchange - log gt_dc|, so log dchange is the log motion in depth.
Its sign convention is checked against our GT (log d0/d1) on K-160 by 79_cache_expansion (field `sign_check`)."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


class ScaleFlowPP:
    def __init__(
        self,
        repo: Path,
        weights: Path,
        iters: int = 12,
        mixed_precision: bool = True,
        arch: str = "scaleflowpp",
    ):
        """arch: 'scaleflowpp' (ResScale_AB) or 'tpcv' (RAFT343used = TPCV / CSCV, CVPR 2023)."""
        repo = Path(repo)
        sys.path[:0] = [str(repo), str(repo / "core")]
        from core.raft_cscv import RAFT343used  # noqa: E402
        from core.scale_flowpp import ResScale_AB  # noqa: E402
        from core.utils.utils import InputPadder  # noqa: E402

        self.Padder, self.iters = InputPadder, iters
        args = argparse.Namespace(
            small=False,
            mixed_precision=mixed_precision,
            alternate_corr=False,
            num_heads=1,
            position_only=False,
            position_and_content=False,
            start=0,
            dataset=None,
            model=str(weights),
        )
        self.model = torch.nn.DataParallel(
            ResScale_AB(args) if arch == "scaleflowpp" else RAFT343used(args)
        )
        sd = torch.load(str(weights), map_location="cuda", weights_only=False)
        self.missing = self.model.load_state_dict(sd, strict=False)
        self.model.cuda().eval()

    @torch.no_grad()
    def __call__(self, bgr0, bgr1):
        ims = [
            torch.from_numpy(np.ascontiguousarray(b[:, :, ::-1]))
            .permute(2, 0, 1)
            .float()[None]
            .cuda()
            for b in (bgr0, bgr1)
        ]
        pad = self.Padder(ims[0].shape, mode="kitti", sp=16)
        a, b = pad.pad(*ims)
        _, _, dch = self.model(a, b, iters=self.iters, test_mode=True)
        d = pad.unpad(dch[0]).float().cpu().numpy()
        d = d[0] if d.ndim == 3 else d
        return np.log(np.clip(d, 1e-3, None)).astype(np.float32)
