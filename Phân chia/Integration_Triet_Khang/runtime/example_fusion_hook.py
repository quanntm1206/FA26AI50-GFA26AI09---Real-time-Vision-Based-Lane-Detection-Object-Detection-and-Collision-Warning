"""Template fusion hook for parallel_perception (does NOT implement fusion).

Khang wires a real hook via --fusion-hook package.module:function.

Suggested steps (INTERFACES.md "Khang — phải cung cấp"):
1. Depth in box/mask -> object_distance_median (scale box/mask to depth map resolution).
2. Size / ground-contact cues -> estimate_size_range / estimate_ground_contact_range.
3. fuse_range_cues(...).
4. GeometricRangeFilter.update per track_id.
5. estimate_ttc on range history.
6. TrackFootprint + classify_track_lane_relation (lane ground boundaries).
7. classify_warning -> emit track_range_risk_v1 rows.
"""
from __future__ import annotations

from typing import Any


def hook(
    frame: dict[str, Any],
    track_row: dict[str, Any],
    lane_row: dict[str, Any] | None,
    lane_ground: dict[str, Any] | None,
    depth: dict[str, Any] | None,
    ages_ms: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return track_range_risk_v1 rows for this frame. Template returns [].

    frame may include frame["corridor"]: a corridor_frame_v1 row (or None) with
    assignments[].bin, corridor.source / confidence, and adjacent_left/right
    existence (detected|assumed|none). Fusion rule of thumb:
      - TTC for bin == ego
      - TTC + cut-in watch for adj_* and straddling
      - watch = VRU / predicted entry
      - virtual / assumed corridors are NOT measured -> degrade risk, never
        escalate warnings on them alone.
    """
    return []
