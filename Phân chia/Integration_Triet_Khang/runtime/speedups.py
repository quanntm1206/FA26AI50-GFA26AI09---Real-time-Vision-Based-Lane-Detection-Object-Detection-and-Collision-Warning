"""Opt-in INT-01 speed-ups (default OFF): GMC prefetch, GPU letterbox preprocess.

All helpers are behaviour-preserving when used as specified in CURSOR_TASK /
speedup_protocol_v1. Flags that enable them live on the parallel_perception CLI.
"""
from __future__ import annotations

import logging
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

import numpy as np

_LOG = logging.getLogger(__name__)


def letterbox_geometry(
    h: int,
    w: int,
    imgsz: int | tuple[int, int],
    *,
    auto: bool = False,
    stride: int = 32,
    scaleup: bool = True,
    center: bool = True,
    scale_fill: bool = False,
) -> tuple[tuple[int, int], int, int, int, int]:
    """Match Ultralytics LetterBox padding geometry (new_unpad, top, bottom, left, right).

    new_unpad is (width, height), same as LetterBox.get_params.
    """
    shape = (int(h), int(w))
    new_shape = (int(imgsz), int(imgsz)) if isinstance(imgsz, int) else (int(imgsz[0]), int(imgsz[1]))
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)
    new_unpad = (round(shape[1] * r), round(shape[0] * r))
    dw = float(new_shape[1] - new_unpad[0])
    dh = float(new_shape[0] - new_unpad[1])
    if auto:
        dw, dh = float(np.mod(dw, stride)), float(np.mod(dh, stride))
    elif scale_fill:
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
    if center:
        dw /= 2.0
        dh /= 2.0
    top = round(dh - 0.1) if center else 0
    bottom = round(dh + 0.1)
    left = round(dw - 0.1) if center else 0
    right = round(dw + 0.1)
    return new_unpad, int(top), int(bottom), int(left), int(right)


def _stride_int(stride: Any) -> int:
    if isinstance(stride, (int, float)):
        return int(stride)
    try:
        return int(max(stride))
    except TypeError:
        return int(stride)


def _same_image_buffer(ref: np.ndarray, img: np.ndarray) -> bool:
    """True if ref and img refer to the same ndarray data buffer."""
    if ref is img:
        return True
    try:
        return (
            ref.shape == img.shape
            and ref.__array_interface__["data"][0] == img.__array_interface__["data"][0]
        )
    except Exception:  # noqa: BLE001 — non-ndarray / missing interface → not the same buffer
        return False


class GmcPrefetcher:
    """Overlap BoT-SORT sparseOptFlow GMC with the detector via a single worker thread.

    Pairing is by image buffer identity, not plain FIFO: submit(bgr) stores (bgr, future);
    apply consumes the head only when that buffer is the same as ``img``. On a miss, all
    pending futures are drained (waited, results ignored) and apply falls back to
    synchronous ``orig_apply``.

    A miss can change the warp of that one frame: a stale future may already have run
    ``orig_apply`` on a different frame and advanced GMC state (prevFrame). For exact
    equivalence with sync GMC, ``stats()["misses"]`` must stay 0. Empty queue (e.g. first
    frame before install) falls back to orig_apply without counting a miss.
    """

    def __init__(self) -> None:
        self._ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gmc-prefetch")
        self._pending: deque[tuple[np.ndarray, Future]] = deque()
        self._orig_apply: Callable[..., Any] | None = None
        self._gmc: Any | None = None
        self.installed = False
        self._noop_logged = False
        self._miss_logged = False
        self._hits = 0
        self._misses = 0

    def try_install(self, model: Any) -> bool:
        """Install on model.predictor.trackers[0].gmc when present; sparseOptFlow only."""
        if self.installed:
            return True
        predictor = getattr(model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) if predictor is not None else None
        if not trackers:
            return False
        gmc = getattr(trackers[0], "gmc", None)
        if gmc is None:
            return False
        method = getattr(gmc, "method", None)
        if method != "sparseOptFlow":
            if not self._noop_logged:
                _LOG.info("gmc-prefetch: no-op (gmc.method=%r, need sparseOptFlow)", method)
                self._noop_logged = True
            return False
        self._gmc = gmc
        self._orig_apply = gmc.apply
        pending = self._pending
        orig = self._orig_apply
        self_ref = self

        def _patched_apply(img, detections=None):
            if not pending:
                return orig(img, detections)
            ref, fut = pending[0]
            if _same_image_buffer(ref, img):
                pending.popleft()
                self_ref._hits += 1
                return fut.result()
            # Miss: GMC is stateful — drain every pending future before sync apply.
            while pending:
                _ref, stale = pending.popleft()
                try:
                    stale.result(timeout=30.0)
                except Exception:  # noqa: BLE001 — ignore stale results; state may already advance
                    pass
            self_ref._misses += 1
            if not self_ref._miss_logged:
                _LOG.warning(
                    "gmc-prefetch: pairing miss (pending drained); warp for this frame may "
                    "differ because stale prefetch already advanced GMC state"
                )
                self_ref._miss_logged = True
            return orig(img, detections)

        gmc.apply = _patched_apply  # instance attribute
        self.installed = True
        return True

    def submit(self, bgr: np.ndarray) -> None:
        """Schedule orig GMC apply for this frame (detections unused for sparseOptFlow)."""
        if not self.installed or self._orig_apply is None:
            return
        fut = self._ex.submit(self._orig_apply, bgr)
        self._pending.append((bgr, fut))

    def stats(self) -> dict[str, int]:
        """Return pairing counters: hits (identity match) and misses (drain + sync fallback)."""
        return {"hits": int(self._hits), "misses": int(self._misses)}

    def drain(self) -> None:
        """Cancel/finish pending futures (call before tracker reset)."""
        while self._pending:
            _ref, fut = self._pending.popleft()
            fut.cancel()
            try:
                fut.result(timeout=30.0)
            except Exception:  # noqa: BLE001 — drain must not raise into reset_state
                pass

    def close(self) -> None:
        self.drain()
        self._ex.shutdown(wait=False, cancel_futures=True)


def install_gpu_preprocess(model: Any) -> None:
    """Replace predictor.preprocess with a GPU letterbox path for list[BGR uint8] inputs."""
    import torch
    import torch.nn.functional as F

    predictor = getattr(model, "predictor", None)
    if predictor is None:
        raise ValueError("install_gpu_preprocess requires model.predictor to exist")
    orig = predictor.preprocess

    def gpu_preprocess(im):
        if not isinstance(im, list) or not im or not isinstance(im[0], np.ndarray):
            return orig(im)
        device = predictor.device
        fp16 = bool(getattr(predictor.model, "fp16", False))
        same_shapes = len({tuple(x.shape) for x in im}) == 1
        auto = bool(
            same_shapes
            and getattr(predictor.args, "rect", False)
            and (
                getattr(predictor.model, "format", None) == "pt"
                or (
                    bool(getattr(predictor.model, "dynamic", False))
                    and getattr(predictor.model, "format", None) != "imx"
                )
            )
        )
        stride = _stride_int(getattr(predictor.model, "stride", 32))
        imgsz = predictor.imgsz
        batch = []
        for arr in im:
            if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
                return orig(im)
            h, w = int(arr.shape[0]), int(arr.shape[1])
            new_unpad, top, bottom, left, right = letterbox_geometry(
                h, w, imgsz, auto=auto, stride=stride
            )
            nw, nh = int(new_unpad[0]), int(new_unpad[1])
            # One uint8 upload, then CHW + BGR->RGB on device.
            t = torch.from_numpy(np.ascontiguousarray(arr)).to(device, non_blocking=True)
            t = t.permute(2, 0, 1).flip(0).unsqueeze(0).float()
            if (w, h) != (nw, nh):
                t = F.interpolate(
                    t, size=(nh, nw), mode="bilinear", align_corners=False, antialias=False
                )
            if top or bottom or left or right:
                t = F.pad(t, (left, right, top, bottom), value=114.0)
            batch.append(t)
        out = batch[0] if len(batch) == 1 else torch.cat(batch, dim=0)
        out = out.half() if fp16 else out.float()
        out = out / 255.0
        return out

    predictor.preprocess = gpu_preprocess  # instance attribute
