"""Metric3D v2 (torch.hub) metric-depth inference; preprocess/postprocess match the official hubconf demo."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

HUB_REPO = "yvanyin/metric3d"
PAD_VALUE = (123.675, 116.28, 103.53)
MEAN = np.asarray(PAD_VALUE, dtype=np.float32)
STD = np.asarray((58.395, 57.12, 57.375), dtype=np.float32)


def preprocess(rgb_uint8_hw3: np.ndarray, fx: float, fy: float, cx: float, cy: float, input_hw):
    """Keep-ratio resize + pad + ImageNet-style norm → CHW float32; also scaled intrinsics and pad."""
    input_h, input_w = int(input_hw[0]), int(input_hw[1])
    h, w = rgb_uint8_hw3.shape[:2]
    scale = min(input_h / h, input_w / w)
    rgb = cv2.resize(rgb_uint8_hw3, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    rh, rw = rgb.shape[:2]
    pad_h, pad_w = input_h - rh, input_w - rw
    pad_h_half, pad_w_half = pad_h // 2, pad_w // 2
    pad = (pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half)
    # float pad so constant equals MEAN exactly (uint8 would truncate 123.675)
    rgb = cv2.copyMakeBorder(rgb.astype(np.float32), pad[0], pad[1], pad[2], pad[3],
                             cv2.BORDER_CONSTANT, value=list(PAD_VALUE))
    chw = ((rgb - MEAN) / STD).transpose(2, 0, 1)
    scaled = (float(fx) * scale, float(fy) * scale, float(cx) * scale, float(cy) * scale)
    return chw.astype(np.float32), pad, scaled, float(scale)


def postprocess(pred_hw: np.ndarray, pad, orig_hw, fx_scaled: float) -> np.ndarray:
    """Unpad → resize to original HW → de-canonical scale → clip to [0, 300] metres."""
    top, bottom, left, right = (int(v) for v in pad)
    pred = np.asarray(pred_hw, dtype=np.float32)
    h, w = pred.shape[:2]
    pred = pred[top: h - bottom, left: w - right]
    oh, ow = int(orig_hw[0]), int(orig_hw[1])
    pred = cv2.resize(pred, (ow, oh), interpolation=cv2.INTER_LINEAR)
    pred = pred * (float(fx_scaled) / 1000.0)
    return np.clip(pred, 0.0, 300.0).astype(np.float32)


class Metric3D:
    def __init__(self, variant: str = "vit_small", input_hw=(616, 1064), model=None, device=None) -> None:
        import torch

        self.torch = torch
        self.variant = variant
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if model is None:
            model = torch.hub.load(HUB_REPO, f"metric3d_{variant}", pretrain=True, trust_repo=True)
            model = model.to(self.device).eval()
        self.model = model

    def __call__(self, bgr: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        chw, pad, scaled, _scale = preprocess(rgb, fx, fy, cx, cy, self.input_hw)
        x = self.torch.from_numpy(np.ascontiguousarray(chw))[None].to(self.device)
        with self.torch.inference_mode():
            pred_depth, _confidence, _output_dict = self.model.inference({"input": x})
        pred = pred_depth.detach().float().cpu().numpy().reshape(pred_depth.shape[-2:])
        return postprocess(pred, pad, rgb.shape[:2], scaled[0])

    def weights_info(self) -> dict:
        info: dict = {"variant": self.variant, "hub_repo": HUB_REPO}
        import torch

        ckpt = Path(torch.hub.get_dir()) / "checkpoints" / f"metric_depth_{self.variant}_800k.pth"
        if ckpt.is_file():
            from geodepth.io import sha256_file

            info["sha256"] = sha256_file(ckpt)
            info["bytes"] = ckpt.stat().st_size
        return info
