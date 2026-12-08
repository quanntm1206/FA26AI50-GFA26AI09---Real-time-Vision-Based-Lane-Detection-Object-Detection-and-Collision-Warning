"""v12 D4: image-border truncation of the box decides which depth cues may be trusted.

A box whose edge lies within `margin_px` of the image border is cut by the border:
  top or bottom edge touching -> the box HEIGHT is too small -> height cue (V2-M) Z too large: unreliable ("cut" group);
  bottom edge touching        -> the ground-contact row is outside the image -> ground-plane cue (GP) invalid (dropped);
  left or right edge touching only -> height intact but the object is only partly visible ("side" group);
  width cue (optional, `use_width`, Z = fx * W1[class] / w): only for the "cut" group when the width is not cut (no L / R contact).
Two ways to handle a cut height cue (selected by CV):
  recal=False  the std of the height cue of the cut group is multiplied by `infl_h` (np.inf = drop the cue);
  recal=True   the height cue of the "cut" and "side" groups gets its OWN bias and sigma(Z), fitted on TRAIN boxes of that group
               (all truncation levels, matched detections): the cut height always over-estimates Z, so the bias is a correction.
If every cue of a box is dropped the height cue is kept so a depth is always returned.
Inputs are plain arrays (boxes xyxy in pixels, image size), outputs arrays; no labels are used at run time."""

import numpy as np

DEFAULT = dict(margin_px=5.0, infl_h=3.0, use_width=False, infl_w=3.0, recal=False)
CLEAN, SIDE, CUT = 0, 1, 2  # group ids of a box


def touch_flags(x1, y1, x2, y2, img_w, img_h, margin_px) -> np.ndarray:
    """(N,4) bool: left, right, top, bottom edge within margin_px of the image border."""
    x1, y1, x2, y2, W, H = (
        np.atleast_1d(np.asarray(v, float)) for v in (x1, y1, x2, y2, img_w, img_h)
    )
    return np.stack(
        [x1 <= margin_px, x2 >= W - margin_px, y1 <= margin_px, y2 >= H - margin_px],
        axis=1,
    )


def groups(flags: np.ndarray) -> np.ndarray:
    """(N,) int: CUT (top or bottom contact), SIDE (left / right contact only), CLEAN."""
    L, R, T, B = (flags[:, i] for i in range(4))
    return np.where(T | B, CUT, np.where(L | R, SIDE, CLEAN))


def cue_multipliers(flags: np.ndarray, p=DEFAULT) -> dict:
    """Per-cue sigma multipliers (N,): h (height), gp (ground plane), w (width). inf = cue dropped."""
    L, R, T, B = (flags[:, i] for i in range(4))
    h = np.where(T | B, 1.0 if p["recal"] else p["infl_h"], 1.0)
    gp = np.where(B, np.inf, 1.0)
    w = (
        np.where((T | B) & ~(L | R), p["infl_w"], np.inf)
        if p["use_width"]
        else np.full(len(flags), np.inf)
    )
    return dict(h=h, gp=gp, w=w)


def reliable_masks(flags: np.ndarray) -> dict:
    """Rows on which each cue is untouched by truncation (used to FIT the clean cue bias / sigma)."""
    L, R, T, B = (flags[:, i] for i in range(4))
    return dict(h=~(T | B | L | R), gp=~B, w=~(L | R))
