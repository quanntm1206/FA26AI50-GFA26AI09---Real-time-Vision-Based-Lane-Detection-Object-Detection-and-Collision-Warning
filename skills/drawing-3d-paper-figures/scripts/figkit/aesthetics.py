"""Aesthetic score (0-100) for a rendered figure, from stem.layout.json + stem.png.

Each criterion returns (penalty, message, suggestion). Penalties are soft: the score never FAILs a figure, it
ranks drafts and tells you what to fix first. See references/aesthetic_rubric.md for the rubric.
Layout coordinates are points with the origin at the bottom-left; the PNG is 300 dpi with the origin top-left.
"""
import math

import numpy as np

PT2PX = 300 / 72.0


# ---------------------------------------------------------------- helpers
def _seg_cross(p, q, r, s):
    """Proper intersection point of segments pq and rs, or None."""
    d = (q[0] - p[0]) * (s[1] - r[1]) - (q[1] - p[1]) * (s[0] - r[0])
    if abs(d) < 1e-9:
        return None
    t = ((r[0] - p[0]) * (s[1] - r[1]) - (r[1] - p[1]) * (s[0] - r[0])) / d
    u = ((r[0] - p[0]) * (q[1] - p[1]) - (r[1] - p[1]) * (q[0] - p[0])) / d
    if 0 < t < 1 and 0 < u < 1:
        return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
    return None


def _shaft(arr, step=2.5):
    """Arrow polyline without its head (the head is the trailing triangle in layout.json), decimated."""
    pts = [tuple(p) for p in arr]
    # the shaft ends where the path first turns back sharply (> 120 deg): everything after is the head outline
    for i in range(1, len(pts) - 1):
        v1 = (pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
        v2 = (pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 > 0 and n2 > 0 and v1[0] * v2[0] + v1[1] * v2[1] < -0.5 * n1 * n2:
            pts = pts[:i + 1]
            break
    out = [pts[0]]
    for p in pts[1:]:
        if math.dist(p, out[-1]) >= step:
            out.append(p)
    if out[-1] != pts[-1]:
        out.append(pts[-1])
    return out


def _rect_gap(a, b):
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def _largest_empty_rect(empty):
    """Area (cells) and bounds of the largest all-True rectangle in a 2D bool grid (histogram method)."""
    R, C = empty.shape
    h = np.zeros(C, int)
    best = (0, None)
    for r in range(R):
        h = np.where(empty[r], h + 1, 0)
        st = []
        for c in range(C + 1):
            cur = h[c] if c < C else 0
            start = c
            while st and st[-1][1] >= cur:
                start, hh = st.pop()
                area = hh * (c - start)
                if area > best[0]:
                    best = (area, (r - hh + 1, start, r, c - 1))
            st.append((start, cur))
    return best


def _px_box(bb, H_pt, shape):
    x0, y0, x1, y1 = bb
    c0, c1 = int(max(0, x0 * PT2PX)), int(min(shape[1], math.ceil(x1 * PT2PX)))
    r0, r1 = int(max(0, (H_pt - y1) * PT2PX)), int(min(shape[0], math.ceil((H_pt - y0) * PT2PX)))
    return r0, r1, c0, c1


def _rel_lum(rgb):
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return lin @ np.array([0.2126, 0.7152, 0.0722])


# ---------------------------------------------------------------- criteria
def crossings(lay):
    shafts = [_shaft(a) for a in lay.get("arrows", []) if len(a) >= 2]
    n, where = 0, []
    for i in range(len(shafts)):
        for j in range(i + 1, len(shafts)):
            A, B = shafts[i], shafts[j]
            ends = [A[0], A[-1], B[0], B[-1]]
            for k in range(len(A) - 1):
                for m in range(len(B) - 1):
                    x = _seg_cross(A[k], A[k + 1], B[m], B[m + 1])
                    if x and min(math.dist(x, e) for e in ends) > 6:     # crossing near a shared port is fine
                        n += 1
                        where.append(x)
                        break
                else:
                    continue
                break
    pen = min(15, 5 * n)
    return pen, f"{n} arrow crossings", ("re-route with elbow/via points or reorder nodes so flows do not cross"
                                         if n else "")


def alignment(lay):
    """Same-sized blocks whose centres or edges are almost, but not exactly, aligned (0.4-3 pt off) look sloppy.
    Differently sized blocks (pyramids, tapering stages) are offset on purpose, so only similar sizes are compared."""
    bbs = [b["bbox"] for b in lay["blocks"] if not str(b["tag"]).startswith(("icon:", "face:"))
           and (b["bbox"][2] - b["bbox"][0]) > 4 and (b["bbox"][3] - b["bbox"][1]) > 4]
    near, pairs = 0, 0
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            a, b = bbs[i], bbs[j]
            wa, wb, ha, hb = a[2] - a[0], b[2] - b[0], a[3] - a[1], b[3] - b[1]
            if abs(wa - wb) > 0.15 * max(wa, wb) or abs(ha - hb) > 0.15 * max(ha, hb):
                continue
            pairs += 1
            if min(abs((a[1] + a[3]) / 2 - (b[1] + b[3]) / 2), abs((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2)) < 0.4:
                continue        # aligned on one axis already
            if any(0.4 < abs(va - vb) < 3.0 for va, vb in (((a[1] + a[3]) / 2, (b[1] + b[3]) / 2),
                                                             ((a[0] + a[2]) / 2, (b[0] + b[2]) / 2))):
                near += 1
    pen = min(10, 2 * near)
    return pen, f"{near} near-miss alignments among {pairs} same-size block pairs", (
        "snap 'pos' values to a common grid / use 'layouts' so rows and columns line up exactly" if pen else "")


def ink_balance(gray):
    ink = 1 - gray
    H, W = ink.shape
    q = [ink[:H // 2, :W // 2].sum(), ink[:H // 2, W // 2:].sum(), ink[H // 2:, :W // 2].sum(), ink[H // 2:, W // 2:].sum()]
    lo, hi = max(min(q), 1e-6), max(q)
    r = hi / lo
    pen = 0 if r < 3 else min(10, round(2.5 * (r - 3)))
    names = ["top-left", "top-right", "bottom-left", "bottom-right"]
    return pen, f"ink quadrant ratio {r:.1f} (densest {names[int(np.argmax(q))]}, sparsest {names[int(np.argmin(q))]})", (
        f"move detail toward the {names[int(np.argmin(q))]} or shrink the canvas there" if pen else "")


def empty_space(gray, lay):
    """Largest blank rectangle inside the drawing's ink bounding box."""
    ink = gray < 0.97
    rows, cols = np.where(ink)
    if not len(rows):
        return 0, "blank", ""
    sub = ink[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    cell = max(8, int(min(sub.shape) / 24))
    R, C = sub.shape[0] // cell, sub.shape[1] // cell
    if R < 2 or C < 2:
        return 0, "figure too small to judge empty space", ""
    g = sub[:R * cell, :C * cell].reshape(R, cell, C, cell).any(axis=(1, 3))
    area, bounds = _largest_empty_rect(~g)
    frac = area / (R * C)
    pen = 0 if frac < 0.12 else min(12, round(60 * (frac - 0.12)))
    where = ""
    if bounds:
        r0, c0, r1, c1 = bounds
        cy, cx = (r0 + r1 + 1) / 2 / R, (c0 + c1 + 1) / 2 / C
        where = f" around ({cx:.0%} from left, {cy:.0%} from top)"
    return pen, f"largest empty region {frac:.0%} of the drawing{where}", (
        "fill it (move a panel/legend/zoom there) or tighten the layout; set a smaller height" if pen else "")


def margins(gray):
    ink = gray < 0.97
    rows, cols = np.where(ink)
    if not len(rows):
        return 0, "blank", ""
    H, W = gray.shape
    m = [cols.min() / W, 1 - (cols.max() + 1) / W, rows.min() / H, 1 - (rows.max() + 1) / H]
    worst = max(m)
    pen = 0 if worst < 0.06 else min(6, round(60 * (worst - 0.06)))
    side = ["left", "right", "top", "bottom"][int(np.argmax(m))]
    return pen, f"widest page margin {worst:.0%} ({side})", ("something invisible extends the canvas on the " + side +
                                                               " - remove it or move the content" if pen else "")


def aspect(lay):
    W, H = lay["width_in"], lay["height_in"]
    r = H / W
    full = W > 5
    lo, hi = (0.18, 0.75) if full else (0.35, 1.3)
    pen = 0 if lo <= r <= hi else min(8, round(20 * (lo - r if r < lo else r - hi)) + 3)
    return pen, f"height/width {r:.2f} ({'double' if full else 'single'}-column; {lo}-{hi} typical)", (
        ("too flat: stack stages in two rows or switch to a column venue" if r < lo else
         "too tall: lay stages out horizontally or use a full-width venue") if pen else "")


def label_distance(lay, gray):
    """A label with no ink within ~10 pt around it floats in empty space and its owner is ambiguous."""
    H_pt = lay["height_in"] * 72
    ink = gray < 0.9
    far = []
    for t in lay["texts"]:
        if t["role"] not in ("label", "block_label"):
            continue
        x0, y0, x1, y1 = t["bbox"]
        r0, r1, c0, c1 = _px_box((x0 - 10, y0 - 10, x1 + 10, y1 + 10), H_pt, ink.shape)
        q0, q1, p0, p1 = _px_box((x0 - 1, y0 - 1, x1 + 1, y1 + 1), H_pt, ink.shape)
        ring = ink[r0:r1, c0:c1].copy()
        ring[q0 - r0:q1 - r0, p0 - c0:p1 - c0] = False
        if ring.mean() < 0.01:
            far.append(f"'{t['s'][:16]}'")
    pen = min(8, 2 * len(far))
    return pen, (f"{len(far)} labels float in empty space: " + ", ".join(far[:4])) if far else "labels sit next to their shapes", (
        "move the label closer (label_pos / label_offset) or add a leader line" if far else "")


def text_contrast(lay, rgb):
    H_pt = lay["height_in"] * 72
    bad = []
    for t in lay["texts"]:
        if t["role"] == "symbol":
            continue
        r0, r1, c0, c1 = _px_box(t["bbox"], H_pt, rgb.shape)
        if r1 - r0 < 3 or c1 - c0 < 3:
            continue
        L = _rel_lum(rgb[r0:r1, c0:c1].reshape(-1, 3))
        lo, hi = np.percentile(L, 3), np.percentile(L, 97)
        ratio = (hi + 0.05) / (lo + 0.05)
        if ratio < 3.0:
            bad.append(f"'{t['s'][:16]}' {ratio:.1f}:1")
    pen = min(12, 3 * len(bad))
    return pen, (f"{len(bad)} low-contrast texts: " + ", ".join(bad[:4])) if bad else "all text has >= 3:1 contrast", (
        "use dark text on light faces (or white on dark), or enable a halo" if bad else "")


def font_sizes(lay):
    sizes = sorted({round(t["size"] * 2) / 2 for t in lay["texts"] if t["role"] != "symbol"})
    pen = 0 if len(sizes) <= 3 else min(6, 2 * (len(sizes) - 3))
    return pen, f"{len(sizes)} distinct font sizes {sizes}", ("use at most 3 sizes (title / body / small)" if pen else "")


def density(lay, gray):
    """Too little ink = sparse 'box-and-arrow' look; far too much = clutter."""
    ink = float((gray < 0.97).mean())
    pen = 0
    msg = f"ink coverage {ink:.0%}"
    sug = ""
    if ink < 0.15:
        pen, sug = min(10, round((0.15 - ink) * 80)), "sparse: add textures/overlays, slices, panels or zoom-ins"
    elif ink > 0.75:
        pen, sug = min(8, round((ink - 0.75) * 40)), "cluttered: drop secondary labels or widen the figure"
    return pen, msg, sug


CRITERIA = [("arrow_crossings", lambda L, g, c: crossings(L)), ("alignment", lambda L, g, c: alignment(L)),
            ("ink_balance", lambda L, g, c: ink_balance(g)), ("empty_space", lambda L, g, c: empty_space(g, L)),
            ("margins", lambda L, g, c: margins(g)), ("aspect_ratio", lambda L, g, c: aspect(L)),
            ("label_distance", lambda L, g, c: label_distance(L, g)), ("text_contrast", lambda L, g, c: text_contrast(L, c)),
            ("font_sizes", lambda L, g, c: font_sizes(L)), ("density", lambda L, g, c: density(L, g))]


def score(lay, png_path, warn_count=0):
    """Return dict(score, items=[(name, penalty, message, suggestion)])."""
    from PIL import Image
    im = Image.open(png_path).convert("RGB")
    rgb = np.asarray(im, float) / 255
    gray = rgb @ np.array([0.299, 0.587, 0.114])
    items = []
    for name, fn in CRITERIA:
        try:
            pen, msg, sug = fn(lay, gray, rgb)
        except Exception as e:  # never let the scorer break the quality gate
            pen, msg, sug = 0, f"skipped ({e})", ""
        items.append((name, pen, msg, sug))
    total = 100 - sum(p for _, p, _, _ in items) - 2 * warn_count
    return dict(score=max(0, int(round(total))), items=items)
