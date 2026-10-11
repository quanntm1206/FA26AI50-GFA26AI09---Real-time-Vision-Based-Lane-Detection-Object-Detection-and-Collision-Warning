"""Thin adapter: parallel_perception --fusion-hook khang.fusion_hook:hook -> geodepth FusionEngine.

All logic lives in the geodepth package (adas-geodepth repo, `pip install -e`); configuration comes from
GEODEPTH_HOOK_CONFIG (default: adas-geodepth/configs/integration/hook.yaml) and the env vars it references.
"""
from __future__ import annotations

from geodepth.integration.handoff_hook import hook  # noqa: F401  (re-exported for --fusion-hook)
