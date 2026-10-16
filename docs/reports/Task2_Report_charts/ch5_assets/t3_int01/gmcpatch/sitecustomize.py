# Loaded automatically when this folder is on PYTHONPATH; only acts if GMC_TARGET_W is set (see gmc_scale_patch.py).
import os

if os.environ.get("GMC_TARGET_W"):
    import gmc_scale_patch  # noqa: F401
