"""Tighten a detector box around the object outline (method C).

Same logic as paper-tomas2023-trisim/src/trisim/methods/contour.py (grayscale -> Gaussian blur -> Canny -> external contours ->
polygon approximation -> bounding rectangle). The result never grows the input box; if no usable contour is found the
input box is returned unchanged. The constants come from config v4.contour (the paper's example values)."""
import cv2
import numpy as np


def tighten_box(image_bgr: np.ndarray, box, p: dict) -> list:
    """box = x1,y1,x2,y2 in pixels; p = cfg['v4']['contour'] (blur_ksize, canny_low, canny_high, approx_eps_frac, min_area_frac)."""
    h_img, w_img = image_bgr.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    xa, ya, xb, yb = max(0, x1), max(0, y1), min(w_img, x2), min(h_img, y2)
    if xb - xa < 4 or yb - ya < 4:
        return list(box)
    gray = cv2.cvtColor(image_bgr[ya:yb, xa:xb], cv2.COLOR_BGR2GRAY)
    k = p["blur_ksize"]
    edges = cv2.Canny(cv2.GaussianBlur(gray, (k, k), 0), p["canny_low"], p["canny_high"])
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return list(box)
    pts = np.vstack([cv2.approxPolyDP(c, p["approx_eps_frac"] * cv2.arcLength(c, True), True) for c in contours])
    bx, by, bw, bh = cv2.boundingRect(pts)
    if bw * bh < p["min_area_frac"] * (xb - xa) * (yb - ya):
        return list(box)
    return [float(xa + bx), float(ya + by), float(xa + bx + bw), float(ya + by + bh)]
