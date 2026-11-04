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
    if landscape:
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


ICONS = dict(phone=phone, camera=camera, gpu=gpu, worker=gpu, chip=chip, npu=chip, server=server,
             car=car, monitor=monitor, hmi=monitor, warning=warning, module=module, stack=stack)
