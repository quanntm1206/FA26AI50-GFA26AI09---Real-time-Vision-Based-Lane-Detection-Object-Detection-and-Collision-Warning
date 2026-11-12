# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/rv2/paths.py
"""Artifact root for the vendored Lane RV2 research modules (see scripts/lane/vendor_rv2.py)."""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_ARTIFACTS = "E:/FA26AI71_Quan/artifacts/lane/intrusion_next"


def artifacts_root() -> Path:
    return Path(os.environ.get("QUAN_LANE_ARTIFACTS", DEFAULT_ARTIFACTS))


def art(name: str) -> Path:
    """Original artifact directory of a vendored module (protocols, selections, samples and outputs live there)."""
    return artifacts_root() / name
