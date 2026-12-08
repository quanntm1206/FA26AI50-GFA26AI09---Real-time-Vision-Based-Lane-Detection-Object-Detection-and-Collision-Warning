"""v6: per-object statistics of a pretrained metric depth model (Depth Anything V2 Metric Outdoor, Hugging Face transformers).

Only box-level numbers are kept (percentile of depth inside a ROI of the box), never the full depth maps."""

import hashlib
import os
from pathlib import Path

import numpy as np


def roi_columns(rois: dict, percentiles) -> list:
    return [f"fm_{r}_p{p}" for r in rois for p in percentiles]


def roi_stats(
    depth: np.ndarray, boxes: np.ndarray, rois: dict, percentiles
) -> np.ndarray:
    """(n_boxes, len(rois)*len(percentiles)) depth percentiles inside each ROI; NaN when the ROI holds no pixel.
    ROI of a box: x in centre +- x_half * width, y from y0 to y1 as fractions of the height from the top."""
    H, W = depth.shape
    out = np.full((len(boxes), len(rois) * len(percentiles)), np.nan)
    for i, (x1, y1, x2, y2) in enumerate(np.asarray(boxes, float)):
        xc, w, h = (x1 + x2) / 2, x2 - x1, y2 - y1
        col = 0
        for r in rois.values():
            a, b = (
                int(np.floor(max(xc - r["x_half"] * w, 0))),
                int(np.ceil(min(xc + r["x_half"] * w, W))),
            )
            c, d = (
                int(np.floor(max(y1 + r["y0"] * h, 0))),
                int(np.ceil(min(y1 + r["y1"] * h, H))),
            )
            patch = depth[c:d, a:b]
            if patch.size:
                out[i, col : col + len(percentiles)] = np.percentile(patch, percentiles)
            col += len(percentiles)
    return out


class DepthModel:
    def __init__(self, cfg: dict, device: str = None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        v6 = cfg["v6"]
        self.cache = Path(os.environ.get("DTT_HF_HOME", v6["hf_home"])) / "hub"
        self.name = v6["fm_model"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(self.name, cache_dir=self.cache, revision=v6.get("fm_revision"))
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(self.name, cache_dir=self.cache, revision=v6.get("fm_revision"))
            .to(self.device)
            .eval()
        )
        self.torch = torch

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    def weights_sha256(self) -> str:
        files = sorted(self.cache.rglob("model.safetensors"))
        files = [f for f in files if self.name.replace("/", "--") in str(f)]
        return hashlib.sha256(files[0].read_bytes()).hexdigest() if files else "unknown"

    def predict(self, images_rgb: list) -> list:
        """Metric depth (m) at the original resolution for each RGB uint8 image (images of different sizes run separately)."""
        if len({im.shape for im in images_rgb}) > 1:
            return [d for im in images_rgb for d in self.predict([im])]
        with self.torch.no_grad():
            inp = self.proc(images=images_rgb, return_tensors="pt").to(self.device)
            out = self.model(**inp)
            post = self.proc.post_process_depth_estimation(
                out, target_sizes=[im.shape[:2] for im in images_rgb]
            )
        return [p["predicted_depth"].float().cpu().numpy() for p in post]
