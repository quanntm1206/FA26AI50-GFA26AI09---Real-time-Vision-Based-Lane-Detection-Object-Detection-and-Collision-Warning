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


def cuboid(cv, x, y, t, h, d, kind, tag=None, z=1.0, ls="-", alpha=1.0, texture=None, texture_face=None):
    """Front face lower-left at (x, y). Returns anchor points for arrows and labels.
    texture: optional RGBA array mapped onto the side face (the large W x H face), e.g. a feature map."""
    c = style.color(kind)
    cv.use_kind(kind) if kind in style.KIND_COLORS else None
    dx, dy = recede(d)
    front = [(x, y), (x + t, y), (x + t, y + h), (x, y + h)]
    top = [(x, y + h), (x + t, y + h), (x + t + dx, y + h + dy), (x + dx, y + h + dy)]
    right = [(x + t, y), (x + t + dx, y + dy), (x + t + dx, y + h + dy), (x + t, y + h)]
    ec = style.shade(c, style.EDGE_DARKEN)
    style.soft_shadow(cv, [(x, y), (x + t, y), (x + t + dx, y + dy), (x + dx, y + dy)], z=z - 0.5)
    cv.poly(front, style.shade(c, style.LIGHT_FRONT), ec, style.LINE_W, z, alpha, ls, tag=tag)
    cv.poly(top, style.shade(c, style.LIGHT_TOP), ec, style.LINE_W, z, alpha, ls)
    cv.poly(right, style.shade(c, style.LIGHT_SIDE), ec, style.LINE_W, z, alpha, ls)
    if texture is not None:
        face = texture_face or ("side" if dx >= t else "front")
        if face == "front":
            cv.image(texture, (x, y), (t, 0), (0, h), z=z + 0.001, alpha=0.9, outline=ec, lw=style.LINE_W)
        else:
            cv.image(texture, (x + t, y), (dx, dy), (0, h), z=z + 0.001, alpha=0.9, outline=ec, lw=style.LINE_W)
    return dict(
        on=(x + t / 2, y + h / 2),
        x=x, y=y, t=t, h=h, d=d, dx=dx, dy=dy,
        left=(x, y + h / 2),
        right=(x + t + dx / 2, y + h / 2 + dy / 2),        # centre of the side face
        out=(x + t + dx, y + h / 2 + dy),                   # outer (far) edge of the side face: arrows exit here
        top=(x + t / 2 + dx / 2, y + h + dy / 2),
        bottom=(x + t / 2, y),
        center=(x + t / 2 + dx / 2, y + h / 2 + dy / 2),
        xmax=x + t + dx, ymax=y + h + dy,
    )


def grid_lines(cv, a, n=(4, 4, 4), color="#00000040", lw=0.3, z=1.05):
    """Voxel grid lines on the three visible faces of a cuboid (BEV queries / tensors as cells)."""
    x, y, t, h, dx, dy = a["x"], a["y"], a["t"], a["h"], a["dx"], a["dy"]
    nt, nh, nd = n
    for i in range(1, nt):           # vertical lines on front + across top
        xx = x + t * i / nt
        cv.line([(xx, y), (xx, y + h), (xx + dx, y + h + dy)], color, lw, z)
    for j in range(1, nh):           # horizontal lines on front + up the side
        yy = y + h * j / nh
        cv.line([(x, yy), (x + t, yy), (x + t + dx, yy + dy)], color, lw, z)
    for k in range(1, nd):           # receding lines on top + side
        fx, fy = dx * k / nd, dy * k / nd
        cv.line([(x + fx, y + h + fy), (x + t + fx, y + h + fy), (x + t + fx, y + fy)], color, lw, z)


SLAB_ANGLE = math.radians(32)
SLAB_K = 0.75


def slab(cv, x, y, w, d, th, kind, texture=None, tag=None, z=1.0, ls="-", alpha=1.0):
    """Flat plate lying on the ground plane (YOLOP / HybridNets / CLRNet style feature map).
    Front edge lower-left at (x, y), width w, receding depth d, thickness th. Optional texture on the top."""
    c = style.color(kind)
    if kind in style.KIND_COLORS:
        cv.use_kind(kind)
    dx, dy = SLAB_K * d * math.cos(SLAB_ANGLE), SLAB_K * d * math.sin(SLAB_ANGLE)
    ec = style.shade(c, style.EDGE_DARKEN)
    front = [(x, y), (x + w, y), (x + w, y + th), (x, y + th)]
    right = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + th + dy), (x + w, y + th)]
    style.soft_shadow(cv, [(x, y), (x + w, y), (x + w + dx, y + dy), (x + dx, y + dy)], z=z - 0.5)
    top = [(x, y + th), (x + w, y + th), (x + w + dx, y + th + dy), (x + dx, y + th + dy)]
    cv.poly(front, style.shade(c, 0.92), ec, style.LINE_W, z, alpha, ls, tag=tag)
    cv.poly(right, style.shade(c, style.LIGHT_SIDE), ec, style.LINE_W, z, alpha, ls)
    if texture is not None:
        cv.image(texture, (x, y + th), (w, 0), (dx, dy), z=z + 0.001, outline=ec, lw=style.LINE_W)
    else:
        cv.poly(top, style.shade(c, 1.25), ec, style.LINE_W, z, alpha, ls)
    if tag:   # invisible top face: lets check_figure.py verify that "on" labels stay on the slab
        cv.poly(top, None, None, 0, z - 0.02, tag="face:" + tag)
    return dict(x=x, y=y, t=w, h=th, d=d, dx=dx, dy=dy,
                left=(x + dx / 2, y + th + dy / 2), right=(x + w + dx / 2, y + th / 2 + dy / 2),
                out=(x + w + dx, y + th + dy / 2), top=(x + w / 2 + dx / 2, y + th + dy / 2),
                bottom=(x + w / 2, y), center=(x + w / 2 + dx / 2, y + th + dy / 2),
                on=(x + 0.3 * w + dx / 2, y + th + dy / 2), xmax=x + w + dx, ymax=y + th + dy)   # left part: arrows use the centre


def module_box(cv, x, y, w, h, kind, tag=None, z=1.0, dashed=False, ec=None, depth=0.0):
    """Rounded module box (transformer layer, Conv/FC block, loss box). depth > 0 adds a thin 3D edge."""
    c = style.color(kind)
    if kind in style.KIND_COLORS:
        cv.use_kind(kind)
    ec = style.color(ec) if ec else style.shade(c, 0.55)
    if depth > 0:
        cv.rbox(x + depth, y - depth, w, h, style.shade(c, 0.7), ec, style.LINE_W, z - 0.01, r=0.1)
    cv.rbox(x, y, w, h, style.shade(c, 1.15), ec, 0.7, z, ls="--" if dashed else "-", r=min(0.14, h / 3), tag=tag)
    return dict(x=x, y=y, t=w, h=h, d=0, dx=0, dy=0, left=(x, y + h / 2), right=(x + w, y + h / 2),
                out=(x + w, y + h / 2), top=(x + w / 2, y + h), bottom=(x + w / 2, y), center=(x + w / 2, y + h / 2),
                on=(x + w / 2, y + h / 2), xmax=x + w, ymax=y + h)


def trapezoid(cv, x, y, w, h, kind, tag=None, z=1.0, taper=0.3, narrow="right", dashed=False):
    """Encoder (narrowing) / decoder (widening) block, PETR / MapTR / SAM style."""
    c = style.color(kind)
    if kind in style.KIND_COLORS:
        cv.use_kind(kind)
    d = taper * h / 2
    if narrow == "right":
        pts = [(x, y), (x + w, y + d), (x + w, y + h - d), (x, y + h)]
    else:
        pts = [(x, y + d), (x + w, y), (x + w, y + h), (x, y + h - d)]
    style.soft_shadow(cv, [(x, y), (x + w, y), (x + w, y + 0.05), (x, y + 0.05)], z=z - 0.5, spread=0.02)
    cv.poly(pts, style.shade(c, 1.12), style.shade(c, 0.55), 0.7, z, 1.0, "--" if dashed else "-", tag=tag)
    return dict(x=x, y=y, t=w, h=h, d=0, dx=0, dy=0, left=(x, y + h / 2), right=(x + w, y + h / 2),
                out=(x + w, y + h / 2), top=(x + w / 2, y + h - d), bottom=(x + w / 2, y + d), center=(x + w / 2, y + h / 2),
                on=(x + w / 2, y + h / 2), xmax=x + w, ymax=y + h)


def thumbnail(cv, x, y, w, h, img, tag=None, z=1.0, border="#222222"):
    style.soft_shadow(cv, [(x, y), (x + w, y), (x + w, y + 0.06), (x, y + 0.06)], z=z - 0.5, spread=0.03)
    """Flat image (input frame / prediction) with a thin border, SAM / LaneATT style."""
    cv.image(img, (x, y), (w, 0), (0, h), z=z, outline=border, lw=0.6)
    cv.poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], None, None, 0, z - 0.01, tag=tag)
    return dict(x=x, y=y, t=w, h=h, d=0, dx=0, dy=0, left=(x, y + h / 2), right=(x + w, y + h / 2),
                out=(x + w, y + h / 2), top=(x + w / 2, y + h), bottom=(x + w / 2, y), center=(x + w / 2, y + h / 2),
                on=(x + w / 2, y + h / 2), xmax=x + w, ymax=y + h)


def tokens(cv, x, y, n, s, kind, tag=None, z=1.0, gap=0.25, vertical=True):
    """Column (or row) of n small squares: token / embedding sequence."""
    c = style.color(kind)
    if kind in style.KIND_COLORS:
        cv.use_kind(kind)
    for i in range(n):
        xx, yy = (x, y + i * s * (1 + gap)) if vertical else (x + i * s * (1 + gap), y)
        cv.rbox(xx, yy, s, s, style.shade(c, 1.15), style.shade(c, 0.55), 0.5, z, r=s * 0.12,
                tag=tag if i == 0 else None)
    W = s if vertical else s * (n + (n - 1) * gap)
    H = s * (n + (n - 1) * gap) if vertical else s
    return dict(x=x, y=y, t=W, h=H, d=0, dx=0, dy=0, left=(x, y + H / 2), right=(x + W, y + H / 2),
                out=(x + W, y + H / 2), top=(x + W / 2, y + H), bottom=(x + W / 2, y), center=(x + W / 2, y + H / 2),
                on=(x + W / 2, y + H / 2), xmax=x + W, ymax=y + H)


MATH_SYMBOLS = {"⊗": r"$\otimes$", "⊕": r"$\oplus$", "×": r"$\times$", "⊙": r"$\odot$", "σ": r"$\sigma$",
                "Σ": r"$\Sigma$", "∥": r"$\Vert$"}


def op_node(cv, c, symbol="+", r=0.24, color="lateral", z=7.0, size=7.0):
    """Circle with an operator. Unicode operators are drawn with mathtext (many text fonts lack the glyphs)."""
    col = style.color(color)
    cv.circle(c, r, "white", col, 0.7, z)
    cv.text(c[0], c[1], MATH_SYMBOLS.get(symbol, symbol), size=size, color=col, z=z + 0.5, role="symbol")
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
