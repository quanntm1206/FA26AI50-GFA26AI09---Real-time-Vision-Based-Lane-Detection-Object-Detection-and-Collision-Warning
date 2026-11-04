"""Procedural isometric device icons (no third-party artwork, no licence issues).

Every icon takes the world position (x, y) of its footprint's near-left corner on plane z and
returns dict(cx, cy, r, top): footprint centre, footprint radius (for arrow end points) and height.
"""
from . import style
from .iso import box, face_poly, circle_pts, P, depth_key

STEP = 1e-4


def _seq(x, y, z):
    base = [depth_key(x, y, z)]

    def nxt():
        base[0] += STEP
        return base[0]
    return nxt


def _screen_image(cv, img, xf, y0, y1, z0, z1, zo):
    """Map an image onto the visible +x face (screen left edge at y1, right edge at y0)."""
    from .iso import iso
    o = iso(xf, y1, z0)
    pu, pv = iso(xf, y0, z0), iso(xf, y1, z1)
    cv.image(img, o, (pu[0] - o[0], pu[1] - o[1]), (pv[0] - o[0], pv[1] - o[1]), z=zo, outline="#1E2229", lw=0.4)


def phone(cv, x, y, z, color="device", screen="#7FC8F8", screen_img=None, landscape=False):
    n = _seq(x + 0.1, y + 0.4, z)
    if landscape:      # phone mounted horizontally on the windscreen
        box(cv, x, y, z, 0.15, 1.5, 0.8, color, n(), tag="icon")
        y0, y1, z0, z1 = y + 0.08, y + 1.42, z + 0.08, z + 0.72
    else:
        box(cv, x, y, z, 0.15, 0.8, 1.5, color, n(), tag="icon")
        y0, y1, z0, z1 = y + 0.08, y + 0.72, z + 0.12, z + 1.38
    if screen_img is not None:
        _screen_image(cv, screen_img, x + 0.151, y0, y1, z0, z1, n())
    else:
        face_poly(cv, [(x + 0.151, y0, z0), (x + 0.151, y1, z0), (x + 0.151, y1, z1), (x + 0.151, y0, z1)], screen, n())
    if landscape:     # camera bump on the top edge (visible from above)
        box(cv, x + 0.02, y + 1.15, z + 0.8, 0.1, 0.25, 0.05, "#1B1D21", n())
        return dict(cx=x + 0.08, cy=y + 0.75, r=0.8, top=z + 0.8)
    return dict(cx=x + 0.08, cy=y + 0.4, r=0.45, top=z + 1.5)


def camera(cv, x, y, z, color="device"):
    n = _seq(x + 0.3, y + 0.25, z)
    box(cv, x, y, z, 0.6, 0.5, 0.4, color, n(), tag="icon")
    box(cv, x + 0.1, y + 0.15, z + 0.4, 0.2, 0.2, 0.08, color, n())
    lens = circle_pts(x + 0.601, y + 0.25, z + 0.2, 0.14, plane="yz")
    face_poly(cv, lens, "#1E2229", n(), ec="#9AA5B1", lw=0.5)
    face_poly(cv, circle_pts(x + 0.602, y + 0.25, z + 0.2, 0.06, plane="yz"), "#7FC8F8", n())
    return dict(cx=x + 0.3, cy=y + 0.25, r=0.45, top=z + 0.48)


def gpu(cv, x, y, z, color="neutral", w=1.4, l=0.9, fins=5):
    n = _seq(x + w / 2, y + l / 2, z)
    box(cv, x, y, z, w, l, 0.22, "#2B2F36", n(), tag="icon")
    pitch = (w - 0.3) / max(fins - 1, 1)
    for i in range(fins):
        box(cv, x + 0.15 + i * pitch - 0.04, y + 0.1, z + 0.22, 0.08, l - 0.2, 0.32, color, n())
    return dict(cx=x + w / 2, cy=y + l / 2, r=max(w, l) / 2 + 0.05, top=z + 0.54, front=y + l)


def chip(cv, x, y, z, color="ours", label_color="#FFFFFF"):
    """NPU / SoC: dark package with a coloured die."""
    n = _seq(x + 0.45, y + 0.45, z)
    box(cv, x, y, z, 0.9, 0.9, 0.14, "#2B2F36", n(), tag="icon")
    box(cv, x + 0.2, y + 0.2, z + 0.14, 0.5, 0.5, 0.06, color, n())
    return dict(cx=x + 0.45, cy=y + 0.45, r=0.55, top=z + 0.2)


def server(cv, x, y, z, color="#9AA5B1", units=3):
    n = _seq(x + 0.45, y + 0.45, z)
    for k in range(units):
        box(cv, x, y, z + k * 0.32, 0.9, 0.9, 0.28, color, n(), tag="icon" if k == 0 else None)
        face_poly(cv, [(x + 0.901, y + 0.12, z + k * 0.32 + 0.1), (x + 0.901, y + 0.3, z + k * 0.32 + 0.1),
                       (x + 0.901, y + 0.3, z + k * 0.32 + 0.16), (x + 0.901, y + 0.12, z + k * 0.32 + 0.16)],
                  "#44BB99", n())
    return dict(cx=x + 0.45, cy=y + 0.45, r=0.6, top=z + units * 0.32)


def car(cv, x, y, z, color="#2E86AB"):
    n = _seq(x + 0.8, y + 0.42, z)
    box(cv, x, y, z + 0.15, 1.6, 0.85, 0.35, color, n(), tag="icon")
    box(cv, x + 0.35, y + 0.05, z + 0.5, 0.85, 0.75, 0.3, style.shade(color, 1.3), n())
    # windows on the +x and +y faces of the cabin
    face_poly(cv, [(x + 1.201, y + 0.15, z + 0.56), (x + 1.201, y + 0.7, z + 0.56),
                   (x + 1.201, y + 0.7, z + 0.75), (x + 1.201, y + 0.15, z + 0.75)], "#D7EEF9", n())
    for wx in (0.35, 1.25):
        face_poly(cv, circle_pts(x + wx, y + 0.86, z + 0.2, 0.2, "xz"), "#222222", n(), ec="#000000", lw=0.4)
        face_poly(cv, circle_pts(x + wx, y + 0.87, z + 0.2, 0.08, "xz"), "#BBBBBB", n())
    return dict(cx=x + 0.8, cy=y + 0.42, r=0.9, top=z + 0.8)


def monitor(cv, x, y, z, color="device", screen="#DDEEFF", screen_img=None, w=1.0):
    """Dashboard / HMI display standing on a small foot (w = screen width along y)."""
    n = _seq(x + 0.2, y + w / 2, z)
    box(cv, x, y + w / 2 - 0.15, z, 0.3, 0.3, 0.08, color, n())
    box(cv, x + 0.1, y + w / 2 - 0.05, z + 0.08, 0.1, 0.1, 0.3, color, n())
    h = 0.7 * w
    box(cv, x + 0.05, y, z + 0.38, 0.1, w, h, color, n(), tag="icon")
    y0, y1, z0, z1 = y + 0.06, y + w - 0.06, z + 0.44, z + 0.38 + h - 0.06
    if screen_img is not None:
        _screen_image(cv, screen_img, x + 0.151, y0, y1, z0, z1, n())
    else:
        face_poly(cv, [(x + 0.151, y0, z0), (x + 0.151, y1, z0), (x + 0.151, y1, z1), (x + 0.151, y0, z1)], screen, n())
    return dict(cx=x + 0.15, cy=y + w / 2, r=w / 2 + 0.05, top=z + 0.38 + h)


def warning(cv, x, y, z, color="accent", size=0.8):
    """Upright warning triangle facing the viewer's +y side (vector '!' -- no font glyph needed)."""
    n = _seq(x + size / 2, y, z)
    h = size * 0.87
    tri = [(x, y, z), (x + size, y, z), (x + size / 2, y, z + h)]
    face_poly(cv, tri, color, n(), ec=style.shade(color, 0.6), lw=0.6)
    inner = [(x + size * 0.14, y, z + h * 0.08), (x + size * 0.86, y, z + h * 0.08),
             (x + size / 2, y, z + h * 0.83)]
    face_poly(cv, inner, "#FFFFFF", n())
    bar = [(x + size * 0.46, y, z + h * 0.32), (x + size * 0.54, y, z + h * 0.32),
           (x + size * 0.53, y, z + h * 0.66), (x + size * 0.47, y, z + h * 0.66)]
    face_poly(cv, bar, color, n())
    dot = [(x + size * 0.46, y, z + h * 0.16), (x + size * 0.54, y, z + h * 0.16),
           (x + size * 0.54, y, z + h * 0.25), (x + size * 0.46, y, z + h * 0.25)]
    face_poly(cv, dot, color, n())
    return dict(cx=x + size / 2, cy=y, r=size / 2 + 0.1, top=z + h)


def module(cv, x, y, z, color="neutral", w=1.2, l=0.9, h=0.45):
    """Generic labelled block (software module, buffer, queue...)."""
    n = _seq(x + w / 2, y + l / 2, z)
    box(cv, x, y, z, w, l, h, color, n(), tag="icon")
    return dict(cx=x + w / 2, cy=y + l / 2, r=max(w, l) / 2 + 0.05, top=z + h, front=y + l)


def stack(cv, x, y, z, color="neutral", n_layers=4, w=1.0, l=0.8):
    """Stacked thin slabs, e.g. frames / feature maps / a tensor queue."""
    n = _seq(x + w / 2, y + l / 2, z)
    for k in range(n_layers):
        box(cv, x + k * 0.12, y - k * 0.12, z + k * 0.02, w, l, 0.06, color, n(),
            tag="icon" if k == 0 else None)
    return dict(cx=x + w / 2 + 0.2, cy=y + l / 2 - 0.2, r=max(w, l) / 2 + 0.2, top=z + 0.12 * n_layers)


def gpu_card(cv, x, y, z, color="#76B041", w=1.6, l=0.9):
    """Graphics card lying flat: dark shroud with two fans (projected circles) and a coloured strip."""
    from .iso import iso
    n = _seq(x + w / 2, y + l / 2, z)
    box(cv, x, y, z, w, l, 0.12, "#1E8449" if color == "pcb" else "#2B2F36", n(), tag="icon")
    box(cv, x + 0.05, y + 0.05, z + 0.12, w - 0.1, l - 0.1, 0.16, "#3A3F47", n())
    for fx in (x + w * 0.28, x + w * 0.72):
        face_poly(cv, circle_pts(fx, y + l / 2, z + 0.281, 0.3, "xy"), "#15181C", n(), ec="#6B7280", lw=0.4)
        for k in range(5):                                   # fan blades
            import math
            a = 2 * math.pi * k / 5
            p0 = (fx, y + l / 2, z + 0.282)
            p1 = (fx + 0.26 * math.cos(a), y + l / 2 + 0.26 * math.sin(a), z + 0.282)
            p2 = (fx + 0.26 * math.cos(a + 0.5), y + l / 2 + 0.26 * math.sin(a + 0.5), z + 0.282)
            face_poly(cv, [p0, p1, p2], "#4B5563", n())
    face_poly(cv, [(x + w + 0.001, y + 0.1, z + 0.18), (x + w + 0.001, y + l - 0.1, z + 0.18),
                   (x + w + 0.001, y + l - 0.1, z + 0.24), (x + w + 0.001, y + 0.1, z + 0.24)], color, n())
    return dict(cx=x + w / 2, cy=y + l / 2, r=max(w, l) / 2 + 0.05, top=z + 0.28, front=y + l)


def npu(cv, x, y, z, color="ours", s=0.9):
    """SoC / NPU package with pins on the two visible sides and a coloured die."""
    n = _seq(x + s / 2, y + s / 2, z)
    for k in range(6):                                     # pins (+x and +y sides)
        t = 0.1 + k * (s - 0.2) / 5
        box(cv, x + s, y + t - 0.03, z, 0.12, 0.06, 0.04, "#C0C4CC", n())
        box(cv, x + t - 0.03, y + s, z, 0.06, 0.12, 0.04, "#C0C4CC", n())
    box(cv, x, y, z, s, s, 0.14, "#2B2F36", n(), tag="icon")
    box(cv, x + 0.2 * s, y + 0.2 * s, z + 0.14, 0.6 * s, 0.6 * s, 0.05, color, n())
    return dict(cx=x + s / 2, cy=y + s / 2, r=s / 2 + 0.15, top=z + 0.19, front=y + s)


def cloud(cv, x, y, z, color="#DCE8F5"):
    """Cloud service: stacked rounded 'puffs' (flat discs) on a base slab."""
    n = _seq(x + 0.7, y + 0.5, z)
    box(cv, x, y, z, 1.4, 1.0, 0.1, style.shade(color, 0.85), n(), tag="icon")
    for (dx, dy, dz, r) in ((0.35, 0.5, 0.1, 0.3), (0.75, 0.45, 0.1, 0.38), (1.05, 0.55, 0.1, 0.26), (0.6, 0.5, 0.35, 0.28)):
        face_poly(cv, circle_pts(x + dx, y + dy, z + dz + r * 0.6, r, "xz"), color, n(), ec=style.shade(color, 0.6), lw=0.4)
    return dict(cx=x + 0.7, cy=y + 0.5, r=0.8, top=z + 1.0)


def gauge(cv, x, y, z, value=0.7, color="accent", label_color="#222222"):
    """Upright dial gauge (FPS / temperature): arc track, coloured value arc and a needle, facing +y."""
    import math
    n = _seq(x + 0.4, y, z)
    face_poly(cv, [(x, y, z), (x + 0.8, y, z), (x + 0.8, y, z + 0.6), (x, y, z + 0.6)], "#F4F6F8", n(), ec="#6B7280", lw=0.5)
    cx_, cz_, R = x + 0.4, z + 0.12, 0.32

    def arc(a0, a1, r0, r1, col):
        pts = [(cx_ + r1 * math.cos(a), y, cz_ + r1 * math.sin(a)) for a in [a0 + (a1 - a0) * k / 16 for k in range(17)]]
        pts += [(cx_ + r0 * math.cos(a), y, cz_ + r0 * math.sin(a)) for a in [a1 - (a1 - a0) * k / 16 for k in range(17)]]
        face_poly(cv, pts, col, n())
    arc(0, math.pi, R * 0.72, R, "#D1D5DB")
    arc(math.pi * (1 - value), math.pi, R * 0.72, R, style.color(color))
    a = math.pi * (1 - value)
    face_poly(cv, [(cx_ - 0.02, y, cz_), (cx_ + 0.02, y, cz_), (cx_ + R * 0.9 * math.cos(a), y, cz_ + R * 0.9 * math.sin(a))],
              "#222222", n())
    return dict(cx=x + 0.4, cy=y, r=0.5, top=z + 0.6)


def frame_cards(cv, x, y, z, img=None, n_cards=3, w=0.9, h=0.55):
    """A small stack of image cards standing upright (data packets / frames moving along a flow)."""
    from .iso import iso
    nseq = _seq(x + w / 2, y, z)
    for k in range(n_cards - 1, -1, -1):
        xx, yy = x + 0.12 * k, y - 0.12 * k
        o = iso(xx, yy, z + 0.1)
        pu, pv = iso(xx + w, yy, z + 0.1), iso(xx, yy, z + 0.1 + h)
        if img is not None:
            cv.image(img, o, (pu[0] - o[0], pu[1] - o[1]), (pv[0] - o[0], pv[1] - o[1]), z=nseq(), outline="#222222", lw=0.4)
        else:
            face_poly(cv, [(xx, yy, z + 0.1), (xx + w, yy, z + 0.1), (xx + w, yy, z + 0.1 + h), (xx, yy, z + 0.1 + h)],
                      "#DDEBF7", nseq(), ec="#333333", lw=0.4)
    return dict(cx=x + w / 2, cy=y, r=0.6, top=z + 0.1 + h + 0.12 * n_cards)


ICONS = dict(phone=phone, camera=camera, gpu=gpu, worker=gpu, chip=chip, npu=chip, server=server,
             car=car, monitor=monitor, hmi=monitor, warning=warning, module=module, stack=stack,
             gpu_card=gpu_card, npu_chip=npu, soc=npu, cloud=cloud, gauge=gauge, frames=frame_cards)
