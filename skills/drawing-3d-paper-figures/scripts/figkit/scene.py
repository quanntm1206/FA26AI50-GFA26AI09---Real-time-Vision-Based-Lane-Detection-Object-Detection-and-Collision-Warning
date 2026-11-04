"""Isometric ADAS teaser scene: multi-lane road, ego car, other road users with 3D boxes, ego corridor,
distance / TTC annotations, FCW and LDW zones and the camera frustum (Figure-1 style).

World: lanes across +x (lane i spans [i*lw, (i+1)*lw]); driving direction is -y (up-right on screen);
z up. Distances along y are multiplied by `y_scale` so a 40 m scene stays compact (labels keep real metres).
"""
import math

from . import style
from .iso import iso, P, box, face_poly, circle_pts, depth_key, C30, S30

ROAD = "#5B6068"
MARK = "#F4F4F0"


def _floor(cv, pts, color, alpha=1.0, z=0.3, ec=None, lw=0.0):
    cv.poly(P(*[(x, y, 0.001) for x, y in pts]), style.color(color), ec, lw, z, alpha)


def road(cv, lanes, lw, y0, y1, solid_sides=True, shoulder=1.2):
    W = lanes * lw
    box(cv, -shoulder, y1, -0.35, W + 2 * shoulder, y0 - y1, 0.35, "#C9C5BC", z_order=0.05)    # kerb / verge slab
    _floor(cv, [(0, y1), (W, y1), (W, y0), (0, y0)], ROAD, z=0.08)
    for i in range(lanes + 1):
        x = i * lw
        if (i in (0, lanes)) and solid_sides:
            _floor(cv, [(x - 0.07, y1), (x + 0.07, y1), (x + 0.07, y0), (x - 0.07, y0)], MARK, z=0.1)
        else:
            y = y0
            while y - 1.3 > y1:
                _floor(cv, [(x - 0.06, y - 1.3), (x + 0.06, y - 1.3), (x + 0.06, y), (x - 0.06, y)], MARK, z=0.1)
                y -= 2.6


def vehicle(cv, xc, yr, kind="car", color="#2E86AB", ys=0.45):
    """Vehicle centred at xc with its rear edge at yr, facing -y. Returns its footprint and height."""
    if kind == "moto":
        w, L, h = 0.7, 2.0 * ys, 1.4
    elif kind == "truck":
        w, L, h = 2.4, 9.0 * ys, 3.0
    elif kind == "bus":
        w, L, h = 2.5, 11.0 * ys, 3.1
    else:
        w, L, h = 1.8, 4.5 * ys, 1.45
    x0, y0 = xc - w / 2, yr - L
    key = depth_key(xc, yr - L / 2)
    seq = [key]

    def n():
        seq[0] += 1e-4
        return seq[0]
    col = style.color(color)
    if kind == "moto":
        box(cv, xc - 0.12, y0, 0.0, 0.24, L, 0.55, "#2B2F36", n())
        box(cv, xc - 0.2, y0 + L * 0.35, 0.55, 0.4, L * 0.35, 0.45, col, n())
        box(cv, xc - 0.16, y0 + L * 0.45, 1.0, 0.32, L * 0.2, 0.3, "#F2C94C", n())     # rider helmet
        return dict(x0=x0, y0=y0, x1=x0 + w, y1=yr, h=h, xc=xc)
    box(cv, x0, y0, 0.25, w, L, 0.55 if kind == "car" else h - 0.25, col, n())
    if kind == "bus":       # window band on the visible +x side and the rear (+y) face, white roof stripe
        nw = max(3, int(L / 0.9))
        for k in range(nw):
            wy0 = y0 + 0.15 + k * (L - 0.3) / nw
            face_poly(cv, [(x0 + w + 0.001, wy0, 1.7), (x0 + w + 0.001, wy0 + (L - 0.3) / nw * 0.8, 1.7),
                           (x0 + w + 0.001, wy0 + (L - 0.3) / nw * 0.8, 2.6), (x0 + w + 0.001, wy0, 2.6)], "#26323D", n())
        face_poly(cv, [(x0 + 0.25, yr + 0.001, 1.7), (x0 + w - 0.25, yr + 0.001, 1.7), (x0 + w - 0.25, yr + 0.001, 2.6),
                       (x0 + 0.25, yr + 0.001, 2.6)], "#26323D", n())
    if kind == "car":
        box(cv, x0 + 0.15, y0 + L * 0.25, 0.8, w - 0.3, L * 0.5, 0.55, style.shade(col, 1.25), n())
        # rear window on the visible +y face of the cabin, tail lights on the body's +y face
        face_poly(cv, [(x0 + 0.3, yr - L * 0.25 + 0.001, 0.88), (x0 + w - 0.3, yr - L * 0.25 + 0.001, 0.88),
                       (x0 + w - 0.3, yr - L * 0.25 + 0.001, 1.25), (x0 + 0.3, yr - L * 0.25 + 0.001, 1.25)], "#26323D", n())
    for sx in (0.12, w - 0.42):
        face_poly(cv, [(x0 + sx, yr + 0.001, 0.55), (x0 + sx + 0.3, yr + 0.001, 0.55), (x0 + sx + 0.3, yr + 0.001, 0.68),
                       (x0 + sx, yr + 0.001, 0.68)], "#FF3B30", n())
    for wy in (y0 + L * 0.2, y0 + L * 0.8):        # wheels on the visible +x side
        face_poly(cv, circle_pts(x0 + w + 0.001, wy, 0.3, 0.3, "yz"), "#1B1D21", n())
    return dict(x0=x0, y0=y0, x1=x0 + w, y1=yr, h=h, xc=xc)


def box3d(cv, fp, color="#FFC400", margin=0.15, lw=0.9, before=False):
    """Wire-frame 3D bounding box. Call with before=True (hidden edges, dashed) BEFORE drawing the vehicle and
    before=False (visible edges) AFTER it, so the car sits inside the box."""
    x0, y0, x1, y1, h = fp["x0"] - margin, fp["y0"] - margin, fp["x1"] + margin, fp["y1"] + margin, fp["h"] + margin
    col = style.color(color)
    V = {k: iso(*v) for k, v in dict(a=(x0, y0, 0), b=(x1, y0, 0), c=(x1, y1, 0), d=(x0, y1, 0),
                                     A=(x0, y0, h), B=(x1, y0, h), C=(x1, y1, h), D=(x0, y1, h)).items()}
    hidden = [("a", "b"), ("a", "d"), ("a", "A")]
    edges = [("b", "c"), ("c", "d"), ("A", "B"), ("B", "C"), ("C", "D"), ("D", "A"), ("b", "B"), ("c", "C"), ("d", "D")]
    zk = depth_key((x0 + x1) / 2, y1) + 0.002
    if before:
        for p, q in hidden:
            cv.line([V[p], V[q]], col, lw * 0.7, z=zk - 0.004, ls="--")
    else:
        for p, q in edges:
            cv.line([V[p], V[q]], col, lw, z=zk)
    return V


def floor_arrow(cv, xa, ya, xb, yb, color="#222222", width=0.08, head=0.5, both=True, z=0.4):
    """Flat (double-)arrow lying on the road, e.g. a distance measurement."""
    dx, dy = xb - xa, yb - ya
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    hw = width * 3
    pts = []
    if both:
        pts += [(xa, ya), (xa + ux * head + nx * hw, ya + uy * head + ny * hw), (xa + ux * head + nx * width, ya + uy * head + ny * width)]
    else:
        pts += [(xa + nx * width, ya + ny * width)]
    pts += [(xb - ux * head + nx * width, yb - uy * head + ny * width), (xb - ux * head + nx * hw, yb - uy * head + ny * hw), (xb, yb),
            (xb - ux * head - nx * hw, yb - uy * head - ny * hw), (xb - ux * head - nx * width, yb - uy * head - ny * width)]
    if both:
        pts += [(xa + ux * head - nx * width, ya + uy * head - ny * width), (xa + ux * head - nx * hw, ya + uy * head - ny * hw)]
    else:
        pts += [(xa - nx * width, ya - ny * width)]
    _floor(cv, pts, color, 1.0, z)
