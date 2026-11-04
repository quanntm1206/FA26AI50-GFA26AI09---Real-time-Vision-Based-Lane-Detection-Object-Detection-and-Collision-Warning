"""Isometric (30 deg) primitives for system / pipeline figures.

World axes: +x to the lower right, +y to the lower left, +z up.  Screen (matplotlib, y up):
    X = (x - y) * cos30,   Y = z - (x + y) * sin30
Visible faces of a box: top, +x face, +y face.  Draw back-to-front by increasing (x + y), then z.
"""
import math

from . import style

C30, S30 = math.cos(math.radians(30)), math.sin(math.radians(30))
STROKE = "#33363D"


def iso(x, y, z=0.0):
    return ((x - y) * C30, z - (x + y) * S30)


def P(*xyz):
    return [iso(*p) for p in xyz]


# screen direction of world +x and world +y (used to put text/arrows on planes)
DIR_X = (C30, -S30)
DIR_Y = (-C30, -S30)


def box(cv, x, y, z, w, l, h, color, z_order=None, ec=STROKE, lw=0.5, tag=None):
    """Extruded box with only its 3 visible faces."""
    c = style.color(color)
    zo = z_order if z_order is not None else 1.0 + 0.001 * (x + y + w + l) + 0.0001 * z
    left = P((x, y + l, z), (x + w, y + l, z), (x + w, y + l, z + h), (x, y + l, z + h))     # +y face
    right = P((x + w, y, z), (x + w, y + l, z), (x + w, y + l, z + h), (x + w, y, z + h))    # +x face
    top = P((x, y, z + h), (x + w, y, z + h), (x + w, y + l, z + h), (x, y + l, z + h))
    cv.poly(left, style.shade(c, style.ISO_LEFT), ec, lw, zo)
    cv.poly(right, style.shade(c, style.ISO_RIGHT), ec, lw, zo)
    cv.poly(top, style.shade(c, style.ISO_TOP), ec, lw, zo, tag=tag)
    return zo


def shadow(cv, x, y, z, w, l, off=0.3, alpha=0.12):
    pts = P((x + off, y + off, z), (x + w + off, y + off, z), (x + w + off, y + l + off, z),
            (x + off, y + l + off, z))
    cv.poly(pts, "#000000", None, 0, 0.05, alpha)   # below every platform


def face_poly(cv, pts3d, color, zo, ec=None, lw=0.4):
    cv.poly(P(*pts3d), style.color(color), ec, lw, zo)


def circle_pts(cx, cy, cz, r, plane="xz", n=36):
    out = []
    for k in range(n):
        t = 2 * math.pi * k / n
        a, b = r * math.cos(t), r * math.sin(t)
        out.append((cx + a, cy, cz + b) if plane == "xz" else
                   (cx, cy + a, cz + b) if plane == "yz" else (cx + a, cy + b, cz))
    return out


def arrow_on_plane(cv, p0, p1, z, color="accent", width=0.045, head_w=0.15, head_l=0.3, zo=2.0):
    """Flat arrow lying on plane z, built as a polygon so the head is foreshortened."""
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    hl = min(head_l, 0.6 * L)
    bx, by = x1 - ux * hl, y1 - uy * hl
    poly = [(x0 + nx * width, y0 + ny * width), (bx + nx * width, by + ny * width),
            (bx + nx * head_w, by + ny * head_w), (x1, y1), (bx - nx * head_w, by - ny * head_w),
            (bx - nx * width, by - ny * width), (x0 - nx * width, y0 - ny * width)]
    cv.poly(P(*[(px, py, z) for px, py in poly]), style.color(color), None, 0, zo, tag="flow")


def flat_label(cv, x, y, z, s, size=style.FONT_SIZE, bold=False, color=style.INK, va="bottom",
               role="label"):
    X, Y = iso(x, y, z)
    cv.text(X, Y, s, size=size, bold=bold, color=color, va=va, halo=True, role=role, z=20)


def plane_label(cv, x, y, z, s, size=style.FONT_SMALL, color="#4A5560"):
    """Decal text lying on the horizontal plane z, reading along world +x (text 'up' = world -y)."""
    X, Y = iso(x, y, z)
    cv.plane_text(X, Y, s, DIR_X, (C30, S30), size=size, color=color, z=2.5)


def depth_key(x, y, z=0.0):
    """Painter's-algorithm key: larger = nearer the viewer = drawn later."""
    return 1.0 + 0.01 * (x + y) + 0.001 * z
