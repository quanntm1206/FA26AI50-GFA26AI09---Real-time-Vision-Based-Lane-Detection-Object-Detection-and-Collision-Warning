"""Depth Anything V2 metric inference, identical to the handoff runtime depth backend (RGB, resize, ImageNet norm)."""
from __future__ import annotations

import cv2
import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DepthAnythingV2:
    def __init__(self, model_id: str, input_wh) -> None:
        import torch
        from transformers import AutoModelForDepthEstimation

        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.dev.type == "cuda" else torch.float32
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id, dtype=self.dtype).to(self.dev).eval()
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.dev, dtype=self.dtype).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.dev, dtype=self.dtype).view(1, 3, 1, 1)
        self.w, self.h = input_wh

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = self.torch.from_numpy(np.ascontiguousarray(cv2.resize(rgb, (self.w, self.h)))).to(self.dev)
        x = (x.permute(2, 0, 1)[None].to(self.dtype) / 255.0 - self.mean) / self.std
        with self.torch.inference_mode():
            d = self.model(pixel_values=x).predicted_depth.float().cpu().numpy()
        return np.asarray(d.reshape(d.shape[-2:]), np.float32)
