"""Artifact root for the vendored Lane RV2 research modules (see scripts/lane/vendor_rv2.py)."""
from __future__ import annotations

import os
from pathlib import Path

# Set QUAN_LANE_ARTIFACTS to the artifact tree (on the team PC: E:/FA26AI71_Quan/artifacts/lane/intrusion_next).
# Without it, the same layout is looked up inside this checkout.
DEFAULT_ARTIFACTS = str(Path(__file__).resolve().parents[4] / "artifacts" / "lane" / "intrusion_next")


def artifacts_root() -> Path:
    return Path(os.environ.get("QUAN_LANE_ARTIFACTS", DEFAULT_ARTIFACTS))


def art(name: str) -> Path:
    """Original artifact directory of a vendored module (protocols, selections, samples and outputs live there)."""
    return artifacts_root() / name
