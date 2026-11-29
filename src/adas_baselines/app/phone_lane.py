"""Vendored CLRNet phone replica for PC validation.

Source paths (read-only reference):
  E:/FA26AI71_Quan/lane_worktree/scripts/lane/phone_pipeline_pc.py
  (clrnet_lanes + CropSpec derived from that script; decoder from adas_baselines.lane.rv3.clrnet_decode)

sha256 of source files at time of vendoring:
  phone_pipeline_pc.py:
    3dc434ff96ff4c894ee43d51cfb9a80f8da218c8cdb6020a5cceabd732b0f434
  adas_baselines/lane/rv3/clrnet_decode.py:
    59dad4b9e9ca88563a79bfcd7444ee440355bc3b7624d0efc32d8853c69c6e42

Matches Kotlin CropSpec in LaneTeach.kt (CULane 1640x590 aspect; CLRNet input 800x320 sees the
lower 320/590 of the crop, i.e., top = CUT * ch / ORI_H pixels into the crop).

Pure helpers (crop_params, CropSpec) require no ONNX and are safe to call in unit tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from adas_baselines.lane.rv3 import clrnet_decode as CD

# CULane native frame size (must match Kotlin / phone decoder)
_ASPECT_W = 1640
_ASPECT_H = 590


# ---------------------------------------------------------------------------
# Pure helpers (no ONNX)
# ---------------------------------------------------------------------------

def crop_params(H: int, W: int, top_fraction: float = 0.17) -> tuple[int, int]:
    """Return (top, cropHeight) for a CULane-aspect crop of a WxH frame.

    cropHeight = min(H, int(W / (1640/590)))
    top        = int(top_fraction * H) clamped to [0, H - cropHeight]
    """
    ch = min(H, int(W / (_ASPECT_W / _ASPECT_H)))
    top_raw = int(top_fraction * H)
    top = max(0, min(top_raw, H - ch))
    return top, ch


@dataclass
class CropSpec:
    """CULane-aspect crop specification.  Mirrors Kotlin CropSpec in LaneTeach.kt.

    Args:
        width:         frame width in pixels
        height:        frame height in pixels
        top_fraction:  fraction of frame height used as the top of the crop (default 0.17)

    Attributes:
        cropHeight:  height of the crop (int)
        top:         y-coordinate of the top of the crop (int)
        bottom:      y-coordinate of the bottom of the crop (int, exclusive)
    """
    width: int
    height: int
    top_fraction: float = 0.17
    cropHeight: int = field(init=False)
    top: int = field(init=False)
    bottom: int = field(init=False)

    def __post_init__(self) -> None:
        self.cropHeight = min(self.height, int(self.width / (_ASPECT_W / _ASPECT_H)))
        top_raw = int(self.top_fraction * self.height)
        self.top = max(0, min(top_raw, self.height - self.cropHeight))
        self.bottom = self.top + self.cropHeight


# ---------------------------------------------------------------------------
# CLRNet inference helpers
# ---------------------------------------------------------------------------

def clrnet_lanes(sess, img_bgr: np.ndarray, top: int, ch: int, input_wh: tuple[int, int] = (800, 320)) -> list[dict]:
    """Run CLRNet on a CULane-aspect crop and return lanes in original pixel coords.

    Exact replica of ``clrnet_lanes`` in phone_pipeline_pc.py.

    The CULane-aspect crop ``img_bgr[top : top+ch]`` represents the 1640x590 canonical
    frame.  CLRNet sees only its lower 320/590 of that crop (the top ``CUT/ORI_H`` fraction
    is skipped).  Decoded (x, y) coordinates are mapped back to the original frame by
    scaling: x -> x * W / ORI_W, y -> top + y * ch / ORI_H.

    Args:
        sess:    ONNX InferenceSession for CLRNet-R18 800x320 model.
        img_bgr: BGR image, any height/width (must match the session's expected input scale).
        top:     y-coordinate of the top of the CULane-aspect crop.
        ch:      height of the CULane-aspect crop.
        input_wh: network input (width, height) of the export: (800, 320) deployed, (640, 256) for E5 L-a.

    Returns:
        List of ``{"pts": np.ndarray}`` dicts where each ``pts`` is (N, 2) float64
        ``[[x_orig, y_orig], ...]`` ordered bottom→top.
    """
    W = img_bgr.shape[1]
    # Skip the top CUT rows of the crop (CLRNet only sees the bottom 320/590)
    c0 = top + int(round(CD.CUT * ch / CD.ORI_H))
    crop = img_bgr[c0:top + ch]
    x = cv2.resize(crop, input_wh, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    pred = sess.run(None, {"images": x.transpose(2, 0, 1)[None]})[0][0]
    lanes = CD.decode(pred, img_w=input_wh[0])
    return [
        {
            "pts": np.stack(
                [lane[:, 0] * W / CD.ORI_W,
                 top + lane[:, 1] * ch / CD.ORI_H],
                axis=1,
            )
        }
        for lane in lanes
    ]


def run_clrnet(
    sess,
    img_bgr: np.ndarray,
    top_fraction: float = 0.17,
) -> list[dict]:
    """Full pipeline: compute crop, run CLRNet, return lanes in original pixel coords.

    Args:
        sess:         ONNX InferenceSession for CLRNet-R18 800x320 model.
        img_bgr:      BGR image (H, W, 3) uint8.
        top_fraction: fraction of frame height used as crop top (default 0.17, as on phone).

    Returns:
        List of ``{"pts": np.ndarray}`` lane dicts with (N, 2) float64 points
        ``[[x_orig, y_orig], ...]`` in original pixel coordinates.
    """
    H, W = img_bgr.shape[:2]
    top, ch = crop_params(H, W, top_fraction)
    return clrnet_lanes(sess, img_bgr, top, ch)
