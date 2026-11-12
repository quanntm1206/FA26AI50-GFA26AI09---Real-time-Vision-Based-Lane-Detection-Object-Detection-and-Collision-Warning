# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/app/marking_ref.py
"""Python reference of the phone C16 marking path (MarkingRuntime / MarkingCore in Kotlin).

Reproduces the golden artefacts at:
  E:/FA26AI71_Quan/artifacts/lane/intrusion_next/ed_phone_marking_20261003/
    golden_marking.json   – per-strip normalise / C4 / CNN / frame_decision results
    golden_geometry.json  – ego-geometry indices + strip sampling

Within the tolerances checked by MarkingCoreTest.kt.

Pipeline per frame:
  1. ego_geometry_indices(lanes, W, H)
        → (left_idx, right_idx, y_vp, h) matching MarkingCore.egoGeometry
  2. bdd_marking.strip on each ego boundary (gray + HSV, f = 800*W/1280)
  3. marking_cnn_v5.normalise on the gray strip
  4. fast_marking.decide_and_paint with frozen C4 params → c4_decision + paint_fraction
  5. frame_decision(probs, c4, tau=0.5) – CNN probs gated by C4 multiplicity
  6. Voter.push (5-frame causal majority vote)

C4 frozen params (h3_selection_v1 / MarkingCore):
  {k:3, t_min:6, rho:0.5, double_frac:0.2, o_solid:0.6, g_solid:1.6, g_broken:0.8}
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from adas_baselines.lane.rv2 import bdd_marking as B
from adas_baselines.lane.rv2 import marking_cnn_v5 as C
from adas_baselines.lane.rv2.bdd_marking import near_fit, LANE_W
from adas_baselines.lane.rv3 import fast_marking as F

# ---------------------------------------------------------------------------
# Frozen parameters (do NOT modify – these are committed constants)
# ---------------------------------------------------------------------------

C4_PARAMS: dict[str, Any] = {
    "k": 3,
    "t_min": 6,
    "rho": 0.5,
    "double_frac": 0.2,
    "o_solid": 0.6,
    "g_solid": 1.6,
    "g_broken": 0.8,
}
TAU: float = 0.5
CLASSES = C.CLASSES  # [("solid","single"),("solid","double"),("broken","single"),("broken","double"),("mixed","double")]


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class EgoGeometry:
    """Ego-lane geometry derived from lane detector outputs (no style/type metadata needed)."""
    left_index: int
    right_index: int
    y_vp: float   # vanishing-point row (pixels)
    h: float      # camera height estimate (m = LANE_W / slope_diff)


@dataclass
class MarkDecision:
    """Per-frame or voted marking classification."""
    type: str | None          # "solid" | "broken" | "mixed" | None
    multiplicity: str | None  # "single" | "double" | None
    color: str | None         # "white" | "yellow" | None
    reason: str | None        # None when type is set; error code otherwise

    def to_dict(self) -> dict:
        return {"type": self.type, "multiplicity": self.multiplicity,
                "color": self.color, "reason": self.reason}


@dataclass
class C4Decision:
    """Output of fast_marking.decide_and_paint."""
    type: str | None
    multiplicity: str | None
    color: str | None
    reason: str | None
    frac: float | None   # paint fraction

    @classmethod
    def from_dict(cls, d: dict, frac: float | None) -> "C4Decision":
        return cls(
            type=d.get("type"), multiplicity=d.get("multiplicity"),
            color=d.get("color"), reason=d.get("reason"), frac=frac,
        )


@dataclass
class SideResult:
    """Full per-side result for one frame."""
    strip: np.ndarray | None     # normalised strip (2, 101, W) or None
    c4: C4Decision | None
    decision: MarkDecision       # frame-level (no vote)
    voted: MarkDecision          # after 5-frame majority vote


@dataclass
class MarkingFrame:
    """Output of MarkingRef.process for one frame."""
    ego_geometry: EgoGeometry | None
    results: dict[str, SideResult]  # keys: "left", "right"


# ---------------------------------------------------------------------------
# Core geometry: ego_geometry_indices
# ---------------------------------------------------------------------------

def ego_geometry_indices(
    lanes: list[dict],
    W: int,
    H: int,
) -> tuple[int, int, float, float] | None:
    """Find ego-lane boundaries from a list of ``{"pts": ndarray}`` lane dicts.

    Matches MarkingCore.egoGeometry in Kotlin.  Replicates bdd_marking.ego_geometry
    but returns indices instead of lane objects, and works on CLRNet outputs (no
    style/type metadata required).

    Args:
        lanes: list of lane dicts, each with ``"pts"`` key → (N, 2) ndarray [[x, y], …].
        W:     frame width in pixels.
        H:     frame height in pixels.

    Returns:
        ``(left_idx, right_idx, y_vp, h)`` or ``None`` if ego geometry cannot be found.
        ``y_vp`` is the vanishing-point row; ``h`` is LANE_W / (right_slope - left_slope).
    """
    cands: list[tuple[float, tuple[float, float], int]] = []
    for i, ln in enumerate(lanes):
        pts = np.asarray(ln["pts"], dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 2:
            continue
        if pts[:, 1].max() < 0.6 * H:
            continue
        fit = near_fit(pts, H)
        if fit is None:
            continue
        u_bot = fit[0] * (H - 1) + fit[1]
        cands.append((u_bot, fit, i))

    left = [c for c in cands if c[0] < W / 2 and c[1][0] < 0]
    right = [c for c in cands if c[0] >= W / 2 and c[1][0] > 0]
    if not left or not right:
        return None

    L = max(left, key=lambda c: c[0])
    R = min(right, key=lambda c: c[0])
    (a1, b1), (a2, b2) = L[1], R[1]

    if a2 - a1 <= 1e-3:
        return None
    y_vp = (b1 - b2) / (a2 - a1)
    if not (0.25 * H <= y_vp <= 0.65 * H):
        return None
    h = LANE_W / (a2 - a1)
    if not (0.8 <= h <= 2.5):
        return None

    return L[2], R[2], float(y_vp), float(h)


# ---------------------------------------------------------------------------
# Frame decision (CNN + C4 gate)
# ---------------------------------------------------------------------------

def frame_decision(
    probs: np.ndarray,
    c4: dict | C4Decision,
    tau: float = TAU,
) -> MarkDecision:
    """MarkingCore.frameDecision equivalent.

    Gates the CNN probability vector with the C4 multiplicity (if available) before
    taking argmax.  Mirrors phone_pipeline_pc.py lines ~158–163.

    Args:
        probs: (5,) float32 probability vector over CLASSES.
        c4:    C4 decision dict or dataclass (must have ``multiplicity`` key/attr).
        tau:   confidence threshold; below this returns reason=LOW_CONFIDENCE.

    Returns:
        MarkDecision with type/multiplicity/color set, or type=None on failure.
    """
    p = np.asarray(probs, dtype=np.float32).copy()
    mult = c4.get("multiplicity") if isinstance(c4, dict) else c4.multiplicity
    if mult:
        keep = np.array([cls[1] == mult for cls in CLASSES])
        p = np.where(keep, p, 0.0)
        p_sum = p.sum()
        if p_sum > 1e-9:
            p = p / p_sum

    j = int(np.argmax(p))
    if p[j] < tau:
        return MarkDecision(type=None, multiplicity=None, color=None, reason="LOW_CONFIDENCE")

    cls_type, cls_mult = CLASSES[j]
    # Color from C4 (yellow detection is done by C4 rule)
    c4_color = c4.get("color") if isinstance(c4, dict) else c4.color
    color = c4_color if c4_color else "white"
    return MarkDecision(type=cls_type, multiplicity=cls_mult, color=color, reason=None)


# ---------------------------------------------------------------------------
# 5-frame causal majority voter
# ---------------------------------------------------------------------------

class Voter:
    """Causal 5-frame majority vote, matching MarkingRuntime's per-side voter.

    Exactly reproduces marking_cnn_v5.vote logic: majority by type; on a tie the
    winner gets ``type=None`` with reason ``TYPE_CONFLICT``; the winning frame's
    most recent multiplicity and color are used.
    """

    def __init__(self) -> None:
        self._history: deque[MarkDecision] = deque(maxlen=5)

    def push(self, decision: MarkDecision) -> MarkDecision:
        """Append *decision* to the window and return the voted result."""
        self._history.append(decision)
        type_counts = Counter(d.type for d in self._history if d.type is not None)
        if not type_counts:
            return MarkDecision(type=None, multiplicity=None, color=None, reason=decision.reason)
        top = type_counts.most_common()
        if len(top) > 1 and top[0][1] == top[1][1]:
            return MarkDecision(type=None, multiplicity=None, color=None, reason="TYPE_CONFLICT")
        winning_type = top[0][0]
        # Use the most recent frame that has the winning type
        last = next(d for d in reversed(self._history) if d.type == winning_type)
        return MarkDecision(
            type=winning_type,
            multiplicity=last.multiplicity,
            color=last.color,
            reason=None,
        )

    def reset(self) -> None:
        self._history.clear()


# ---------------------------------------------------------------------------
# MarkingRef – main reference class
# ---------------------------------------------------------------------------

class MarkingRef:
    """Python reference of MarkingRuntime / MarkingCore for golden tests.

    Usage::

        ref = MarkingRef()

        # With ONNX session:
        frame = ref.process(bgr_image, lanes, onnx_session=sess)

        # For golden tests (inject precomputed probs):
        frame = ref.process((gray, hsv), lanes)
        # (pass probs via process_strips for unit testing)
    """

    def __init__(self) -> None:
        self._voters = {"left": Voter(), "right": Voter()}

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def process(
        self,
        image,
        lanes: list[dict],
        onnx_session=None,
        injected_probs: dict[str, np.ndarray] | None = None,
    ) -> MarkingFrame:
        """Process one frame.

        Args:
            image:          BGR ndarray OR (gray, hsv) tuple.
            lanes:          list of ``{"pts": ndarray}`` lane dicts.
            onnx_session:   ONNX InferenceSession for the C16 ensemble model
                            (input name ``"strips"``).  When None, ``injected_probs``
                            must be supplied for a meaningful decision.
            injected_probs: dict ``{"left": probs, "right": probs}`` for testing
                            without an ONNX model.

        Returns:
            MarkingFrame with ego_geometry and per-side SideResult.
        """
        # Decode image
        if isinstance(image, tuple):
            gray, hsv = image
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        H, W = gray.shape
        f = 800.0 * W / 1280.0

        geo = ego_geometry_indices(lanes, W, H)
        if geo is None:
            # as MarkingRuntime.kt: the miss is pushed, so the voter keeps the majority of its window
            no_dec = MarkDecision(None, None, None, "NO_EGO_GEOMETRY")
            results = {
                side: SideResult(strip=None, c4=None, decision=no_dec, voted=self._voters[side].push(no_dec))
                for side in ("left", "right")
            }
            return MarkingFrame(ego_geometry=None, results=results)

        left_idx, right_idx, y_vp, h = geo
        ego_geo = EgoGeometry(left_idx, right_idx, float(y_vp), float(h))

        side_data: list[tuple[str, np.ndarray, np.ndarray, float, dict]] = []
        for side, idx in (("left", left_idx), ("right", right_idx)):
            pts = np.asarray(lanes[idx]["pts"])
            g_strip, yl_strip, xo, *_ = B.strip(gray, hsv, pts, y_vp, h, f)
            x_max = float(xo[1]) if np.isfinite(xo[1]) else float("nan")
            c4_dict, pf = F.decide_and_paint(g_strip, yl_strip, "ok", x_max, C4_PARAMS)
            side_data.append((side, g_strip, yl_strip, x_max, c4_dict))

        # Build batch for ONNX (one call for both sides)
        norms = [C.normalise(sd[1], sd[3]) for sd in side_data]
        if onnx_session is not None:
            batch = np.stack(norms)
            probs_all = onnx_session.run(None, {"strips": batch})[0]
        else:
            probs_all = [
                injected_probs[sd[0]] if (injected_probs and sd[0] in injected_probs) else None
                for sd in side_data
            ]

        results: dict[str, SideResult] = {}
        for i, (side, g_strip, yl_strip, x_max, c4_dict) in enumerate(side_data):
            c4_obj = C4Decision.from_dict(c4_dict, None)
            probs = probs_all[i]
            if not np.isfinite(x_max):
                fd = MarkDecision(None, None, None, "NO_STRIP")  # as MarkingRuntime.kt
            elif probs is None:
                fd = MarkDecision(None, None, None, "NO_ONNX")
            else:
                fd = frame_decision(probs, c4_dict, TAU)
            voted = self._voters[side].push(fd)
            results[side] = SideResult(strip=norms[i], c4=c4_obj, decision=fd, voted=voted)

        return MarkingFrame(ego_geometry=ego_geo, results=results)

    # ------------------------------------------------------------------
    # Convenience method for golden-strip tests (no ONNX required)
    # ------------------------------------------------------------------

    def process_strips(
        self,
        gray_strip: np.ndarray,
        yellow_strip: np.ndarray,
        x_max: float,
        probs: np.ndarray,
        side: str,
        *,
        tau: float = TAU,
    ) -> tuple[C4Decision, MarkDecision, MarkDecision]:
        """Run C4 + frame_decision + voter on pre-sampled strips.

        Intended for golden-file tests that do not require an ONNX model.

        Args:
            gray_strip:   (101, W) float32 gray strip from bdd_marking.strip.
            yellow_strip: (101, W) bool yellow mask.
            x_max:        far-end x observation (metres).
            probs:        (5,) CNN probability vector (precomputed or from ONNX).
            side:         ``"left"`` or ``"right"`` (selects per-side voter).
            tau:          confidence threshold (default 0.5).

        Returns:
            ``(c4_decision, frame_decision, voted_decision)`` tuple.
        """
        g = np.asarray(gray_strip, np.float32)
        yl = np.asarray(yellow_strip, dtype=bool)
        c4_dict, pf = F.decide_and_paint(g, yl, "ok", float(x_max), C4_PARAMS)
        c4_obj = C4Decision.from_dict(c4_dict, pf)
        fd = frame_decision(np.asarray(probs, np.float32), c4_dict, tau=tau)
        voted = self._voters[side].push(fd)
        return c4_obj, fd, voted

    def reset(self) -> None:
        """Reset both voters (e.g. between sessions)."""
        for v in self._voters.values():
            v.reset()
