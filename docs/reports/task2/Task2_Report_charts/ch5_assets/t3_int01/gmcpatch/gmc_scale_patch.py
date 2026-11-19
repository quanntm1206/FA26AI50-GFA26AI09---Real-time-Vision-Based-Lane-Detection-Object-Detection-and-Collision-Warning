"""Task 3 experiment (gmc_scale_protocol_v1.json): run BoT-SORT's GMC on a smaller image.

Ultralytics 8.4.171 builds GMC(method=args.gmc_method) with downscale=2 (not exposed in botsort.yaml). If env GMC_TARGET_W is set,
every GMC.apply() sets self.downscale = max(1, frame_width // GMC_TARGET_W) before running, i.e. GMC works on an image about
GMC_TARGET_W pixels wide. The homography translation is re-scaled by the library with the same self.downscale, so outputs stay in
full-resolution pixels. Unset -> library behaviour unchanged (protocol).
"""
import os

from ultralytics.trackers.utils import gmc as _gmc

_TARGET = int(os.environ.get("GMC_TARGET_W", "0") or 0)
if _TARGET > 0 and not getattr(_gmc.GMC.apply, "_scale_patched", False):
    _orig_apply = _gmc.GMC.apply

    def apply(self, raw_frame, detections=None):
        self.downscale = max(1, int(raw_frame.shape[1]) // _TARGET)
        return _orig_apply(self, raw_frame, detections)

    apply._scale_patched = True
    _gmc.GMC.apply = apply
    if os.environ.get("GMC_PATCH_LOG"):  # proof that the patch is active inside the runtime subprocess
        with open(os.environ["GMC_PATCH_LOG"], "a", encoding="utf-8") as _f:
            _f.write(f"pid {os.getpid()} GMC_TARGET_W={_TARGET}\n")
