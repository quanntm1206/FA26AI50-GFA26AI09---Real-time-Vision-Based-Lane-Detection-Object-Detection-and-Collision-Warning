"""BEV / camera / query primitives (BEVFormer, PETR, Sparse4D, StreamPETR, UniAD style)."""
import math

from . import style
from . import blocks3d as B
from . import textures as T


def _anchors(x, y, w, h):
    return dict(x=x, y=y, t=w, h=h, d=0, dx=0, dy=0, left=(x, y + h / 2), right=(x + w, y + h / 2),
                out=(x + w, y + h / 2), top=(x + w / 2, y + h), bottom=(x + w / 2, y), center=(x + w / 2, y + h / 2),
                on=(x + w / 2, y + h / 2), xmax=x + w, ymax=y + h)


def car_topview(cv, cx, cy, L=0.5, W=0.26, color="#F94FA0", z=3.0):
    """Ego car seen from above: rounded body, windscreen, rear window."""
    cv.rbox(cx - W / 2, cy - L / 2, W, L, color, style.shade(color, 0.55), 0.5, z, r=W * 0.35)
    cv.rbox(cx - W * 0.38, cy + L * 0.08, W * 0.76, L * 0.2, "#2A3440", None, 0, z + 0.01, r=W * 0.1)
    cv.rbox(cx - W * 0.34, cy - L * 0.32, W * 0.68, L * 0.14, "#2A3440", None, 0, z + 0.01, r=W * 0.1)


def camera_ring(cv, x, y, w, h, seed=0, n=6, tag=None, z=1.0):
    """Six camera thumbnails around a top-view ego car (front row / back row), like BEVFormer and MapTR inputs."""
    cols = n // 2
    tw, th = w / cols * 0.92, h * 0.36
    imgs = []
    for k in range(n):
        r_, c_ = divmod(k, cols)
        tx = x + c_ * (w / cols) + (w / cols - tw) / 2
        ty = y + (h - th) if r_ == 0 else y
        img = T.make({"type": "road", "seed": seed + 13 * k, "bend": [-0.25, 0.0, 0.25][c_ % 3]})
        B.thumbnail(cv, tx, ty, tw, th, img, z=z, tag=(tag if k == 0 else None))
        imgs.append((tx, ty))
    car_topview(cv, x + w / 2, y + h / 2, L=h * 0.22, W=h * 0.12, z=z + 0.5)
    if tag:
        cv.poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], None, None, 0, z - 0.02, tag=tag)
    return _anchors(x, y, w, h)


def anchor_cube(cv, x, y, s, color, z=1.0, tag=None):
    """Wire-frame 3D anchor box with dashed hidden edges (Sparse4D / StreamPETR)."""
    col = style.color(color)
    dx, dy = B.recede(s)
    f = [(x, y), (x + s, y), (x + s, y + s), (x, y + s)]
    b = [(px + dx, py + dy) for px, py in f]
    cv.poly(f, style.shade(col, 1.6), col, 0.7, z, 0.6, tag=tag)
    cv.line([b[1], b[2], b[3]], col, 0.7, z + 0.01)
    cv.line([f[1], b[1]], col, 0.7, z + 0.01); cv.line([f[2], b[2]], col, 0.7, z + 0.01); cv.line([f[3], b[3]], col, 0.7, z + 0.01)
    cv.line([f[0], b[0]], col, 0.5, z + 0.01, ls="--"); cv.line([b[0], b[1]], col, 0.5, z + 0.01, ls="--")
    cv.line([b[0], b[3]], col, 0.5, z + 0.01, ls="--")
    return _anchors(x, y, s + dx, s + dy)


def tokens_grid(cv, x, y, rows, cols, s, colors, outline_only=False, gap=0.3, z=1.0, tag=None, dots=False):
    """Grid of query / memory tokens; one colour per row (StreamPETR memory queue, UniAD queries)."""
    for r_ in range(rows):
        col = style.color(colors[r_ % len(colors)])
        for c_ in range(cols):
            if dots and c_ == cols - 2:
                cv.text(x + c_ * s * (1 + gap) + s / 2, y + (rows - 1 - r_) * s * (1 + gap) + s / 2, "···", size=6,
                        color="#444444", role="symbol")
                continue
            xx, yy = x + c_ * s * (1 + gap), y + (rows - 1 - r_) * s * (1 + gap)
            cv.rbox(xx, yy, s, s, None if outline_only else style.shade(col, 1.2), col, 0.8 if outline_only else 0.5,
                    z, r=s * 0.12, tag=tag if (r_ == 0 and c_ == 0) else None)
    W, H = cols * s * (1 + gap) - s * gap, rows * s * (1 + gap) - s * gap
    return _anchors(x, y, W, H)


def timeline(cv, x, y, n, s, current, color="#8EB8E5", future="#DDDDDD", z=1.0, tag=None):
    """Row of frame boxes: history (blue), current (car marker), future (grey) - StreamPETR style."""
    for k in range(n):
        xx = x + k * s * 1.25
        if k == current:
            car_topview(cv, xx + s / 2, y + s / 2, L=s * 0.9, W=s * 0.5, color="#F2C94C", z=z + 0.2)
            continue
        cv.rbox(xx, y, s, s, style.shade(color if k < current else future, 1.1), "#333333", 0.6, z, ls="--", r=s * 0.08,
                tag=tag if k == 0 else None)
    return _anchors(x, y, (n - 1) * s * 1.25 + s, s)


def topk(cv, cx, cy, r=0.22, color="#222222", z=6.0):
    """Hourglass 'top-k filter' symbol."""
    col = style.color(color)
    cv.poly([(cx - r, cy + r), (cx + r, cy + r), (cx, cy)], "white", col, 0.8, z)
    cv.poly([(cx - r, cy - r), (cx + r, cy - r), (cx, cy)], "white", col, 0.8, z)
    return dict(left=(cx - r, cy), right=(cx + r, cy), top=(cx, cy + r), bottom=(cx, cy - r), center=(cx, cy))


def frustum(cv, cam, quad, color="#4E79A7", alpha=0.12, z=0.6):
    """Camera viewing frustum: rays from the camera point to the near corners of a target face, filled lightly."""
    col = style.color(color)
    cv.poly([cam, quad[0], quad[1]], col, None, 0, z, alpha)
    cv.poly([cam, quad[0], quad[3], quad[2], quad[1]], col, None, 0, z - 0.01, alpha * 0.6)
    for q in quad:
        cv.line([cam, q], col, 0.5, z + 0.01, ls="--", alpha=0.8)
    cv.circle(cam, 0.09, col, "white", 0.6, z + 0.02)
