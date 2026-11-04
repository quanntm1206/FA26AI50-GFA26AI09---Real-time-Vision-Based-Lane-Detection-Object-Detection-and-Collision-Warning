"""Oblique (cabinet) 3D tensor blocks for architecture diagrams.

A block is three flat polygons: front (base colour), top (lighter), right side (darker).
Light comes from the top-left; the receding axis is drawn at ANGLE with foreshortening K.
Sizes: thickness ~ log2(channels), height/depth ~ sqrt(spatial size).
"""
import math

from . import style

ANGLE = math.radians(35)
K = 0.5


def recede(d):
    return K * d * math.cos(ANGLE), K * d * math.sin(ANGLE)


def thickness(C, scale=0.18):
    return scale * math.log2(max(C, 2))


def side(S, scale=0.225):
    return scale * math.sqrt(max(S, 1))


def cuboid(cv, x, y, t, h, d, kind, tag=None, z=1.0, ls="-", alpha=1.0):
    """Front face lower-left at (x, y). Returns anchor points for arrows and labels."""
    c = style.color(kind)
    cv.use_kind(kind) if kind in style.KIND_COLORS else None
    dx, dy = recede(d)
    front = [(x, y), (x + t, y), (x + t, y + h), (x, y + h)]
    top = [(x, y + h), (x + t, y + h), (x + t + dx, y + h + dy), (x + dx, y + h + dy)]
    right = [(x + t, y), (x + t + dx, y + dy), (x + t + dx, y + h + dy), (x + t, y + h)]
    ec = style.shade(c, style.EDGE_DARKEN)
    cv.poly(front, style.shade(c, style.LIGHT_FRONT), ec, style.LINE_W, z, alpha, ls, tag=tag)
    cv.poly(top, style.shade(c, style.LIGHT_TOP), ec, style.LINE_W, z, alpha, ls)
    cv.poly(right, style.shade(c, style.LIGHT_SIDE), ec, style.LINE_W, z, alpha, ls)
    return dict(
        x=x, y=y, t=t, h=h, d=d, dx=dx, dy=dy,
        left=(x, y + h / 2),
        right=(x + t + dx / 2, y + h / 2 + dy / 2),        # centre of the side face
        out=(x + t + dx, y + h / 2 + dy),                   # outer (far) edge of the side face: arrows exit here
        top=(x + t / 2 + dx / 2, y + h + dy / 2),
        bottom=(x + t / 2, y),
        center=(x + t / 2 + dx / 2, y + h / 2 + dy / 2),
        xmax=x + t + dx, ymax=y + h + dy,
    )


def op_node(cv, c, symbol="+", r=0.24, color="lateral", z=7.0, size=7.0):
    col = style.color(color)
    cv.circle(c, r, "white", col, 0.7, z)
    cv.text(c[0], c[1], symbol, size=size, color=col, z=z + 0.5, role="symbol")
    return dict(left=(c[0] - r, c[1]), right=(c[0] + r, c[1]), top=(c[0], c[1] + r),
                bottom=(c[0], c[1] - r), center=c)


def group_box(cv, x0, y0, x1, y1, label=None, color="#888888", pad=0.25, size=6.5, label_pos="top-left"):
    pts = [(x0 - pad, y0 - pad), (x1 + pad, y0 - pad), (x1 + pad, y1 + pad), (x0 - pad, y1 + pad)]
    cv.poly(pts, None, color, 0.6, 0.2, 1.0, "--")
    if not label:
        return
    X0, Y0, X1, Y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    pos = {  # (x, y, ha, va): inside the top-left corner by default
        "top-left": (X0 + 0.08, Y1 - 0.06, "left", "top"),
        "top-right": (X1 - 0.08, Y1 - 0.06, "right", "top"),
        "bottom-left": (X0, Y0 - 0.08, "left", "top"),
        "bottom-right": (X1, Y0 - 0.08, "right", "top"),
        "above": (X0, Y1 + 0.06, "left", "bottom"),
    }[label_pos]
    cv.text(pos[0], pos[1], label, size=size, color=color, ha=pos[2], va=pos[3], italic=True, role="group")
