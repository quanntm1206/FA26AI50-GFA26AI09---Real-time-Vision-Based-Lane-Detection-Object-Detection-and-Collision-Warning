#!/usr/bin/env python3
"""Render a 3D tensor-block architecture figure from a JSON spec.

Usage:
  python scripts/render_arch.py --spec assets/examples/resnet18_fpn_clrnet.json --out out/arch \
      [--venue cvpr-full] [--family sans|serif] [--tikz]
Writes out/arch.pdf, .svg, .png (300 dpi), .layout.json (and .tex with --tikz).
See references/spec_schema.md for the spec format.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figkit import Canvas, style, blocks3d as B, export, tikz  # noqa: E402
from figkit import bev as BEV  # noqa: E402

EDGE_STYLE = {"main": ("main", "-"), "lateral": ("lateral", "-"), "skip": ("skip", "--"),
              "optional": ("skip", "--"), "highlight": ("highlight", "-"), "accent": ("accent", "-")}


def dims_label(n):
    if n.get("sublabel") is not None:
        return n["sublabel"]
    if n.get("dims", True) and all(k in n for k in ("C", "H", "W")):
        return f"{n['C']}×{n['H']}×{n['W']}"
    return ""


SHAPES = ("cuboid", "slab", "box", "image", "tokens")
LINE_H = 0.32          # approx. data units per text line (used only for anchors / panel padding)


def node_size(n, ch_s, sp_s):
    shape = n.get("shape", "cuboid")
    if shape == "cuboid":
        if "size" in n:
            return tuple(n["size"])
        return B.thickness(n["C"], ch_s), B.side(n["H"], sp_s), B.side(n["W"], sp_s)
    if shape == "slab":   # (width, depth, thickness)
        if "size" in n:
            w, d = n["size"][:2]
            th = n["size"][2] if len(n["size"]) > 2 else 0.12
            return w, d, th
        return 1.5 * B.side(n["W"], sp_s), 1.2 * B.side(n["H"], sp_s), 0.12
    if shape == "op":
        r = n.get("r", 0.2)
        return 2 * r, 2 * r, 0
    if shape == "anchor":
        s_ = n.get("size", [0.4])[0]
        dx_, dy_ = B.recede(s_)
        return s_, s_, 0
    if shape == "tokens" and n.get("grid"):
        rows, cols = n["grid"]
        s_ = n.get("size", [0.25])[0]
        return cols * s_ * 1.3 - s_ * 0.3, rows * s_ * 1.3 - s_ * 0.3, 0
    if shape == "timeline":
        s_ = n.get("size", [0.4])[0]
        k = n.get("n", 8)
        return (k - 1) * s_ * 1.25 + s_, s_, 0
    if shape == "tokens" and n.get("colors") and not n.get("grid"):
        s_ = n.get("size", [0.3])[0]
        k = n.get("n", len(n["colors"]))
        return s_, s_ * (k + (k - 1) * 0.25), 0
    if shape == "tokens":
        s_ = n.get("size", [0.3])[0]
        k = n.get("n", 5)
        return s_, s_ * (k + (k - 1) * 0.25), 0
    return tuple(n.get("size", [1.6, 0.5]))[:2] + (0,)       # box / image: (w, h)


def draw_slices(cv, n, x, y, tex_cache):
    """Stacked copies behind a node: channels of a tensor or a multi-view image stack (PETR style)."""
    k = int(n.get("slices", 1))
    if k <= 1:
        return
    shape = n.get("shape", "cuboid")
    a, b, c = n["_size"]
    step = n.get("slice_step", [0.12, 0.10])
    from figkit import textures as T
    for i in range(k - 1, 0, -1):
        sx, sy = x + step[0] * i, y + step[1] * i
        if shape == "image":
            spec = dict(n.get("texture") or {"type": "road"}) if not isinstance(n.get("texture"), str) else {"type": n["texture"]}
            spec["seed"] = spec.get("seed", 0) + 11 * i
            img = tex_cache.setdefault(json.dumps(spec, sort_keys=True), T.make(spec))
            B.thumbnail(cv, sx, sy, a, b, img, z=0.9 - 0.01 * i)
        elif shape == "slab":
            B.slab(cv, sx, sy, a, b, c, n.get("kind", "neutral"), z=0.9 - 0.01 * i)
        else:
            B.cuboid(cv, sx, sy, a, b, c, n.get("kind", "neutral"), z=0.9 - 0.01 * i)


def draw_node(cv, n, x, y, tex_cache):
    shape = n.get("shape", "cuboid")
    kind = n.get("kind", "neutral")
    tag = "block:" + n["id"]
    from figkit import textures as T
    draw_slices(cv, n, x, y, tex_cache)
    tex = None
    if n.get("texture"):
        key = json.dumps(n["texture"], sort_keys=True)
        tex = tex_cache.setdefault(key, T.make(n["texture"]))
    a, b, c = n["_size"]
    if shape == "cuboid":
        an = B.cuboid(cv, x, y, a, b, c, kind, tag=tag, ls="--" if n.get("dashed") else "-", texture=tex,
                      texture_face=n.get("texture_face"))
        if n.get("grid"):
            B.grid_lines(cv, an, tuple(n["grid"]))
        return an
    if shape == "slab":
        return B.slab(cv, x, y, a, b, c, kind, texture=tex, tag=tag, ls="--" if n.get("dashed") else "-")
    if shape == "image":
        img = tex if tex is not None else T.make("road")
        return B.thumbnail(cv, x, y, a, b, img, tag=tag)
    if shape == "tokens" and n.get("grid"):
        rows, cols = n["grid"]
        return BEV.tokens_grid(cv, x, y, rows, cols, n.get("size", [0.25])[0], n.get("colors", [kind]),
                               n.get("outline_only", False), tag=tag, dots=n.get("dots", False))
    if shape == "tokens" and n.get("colors"):      # column of tokens, one colour each (query groups)
        return BEV.tokens_grid(cv, x, y, n.get("n", len(n["colors"])), 1, a, n["colors"], n.get("outline_only", False),
                               tag=tag, gap=0.25)
    if shape == "tokens":
        return B.tokens(cv, x, y, n.get("n", 5), a, kind, tag=tag)
    if shape == "camera_ring":
        return BEV.camera_ring(cv, x, y, a, b, seed=n.get("seed", 0), tag=tag)
    if shape == "anchor":
        return BEV.anchor_cube(cv, x, y, a, n.get("kind", "neutral"), tag=tag)
    if shape == "timeline":
        return BEV.timeline(cv, x, y, n.get("n", 8), n.get("size", [0.4])[0], n.get("current", 4), tag=tag)
    if shape == "matrix":
        img = tex if tex is not None else T.make({"type": "attention", "n": n.get("n", 12), "seed": n.get("seed", 0)})
        return B.thumbnail(cv, x, y, a, b, img, tag=tag, border="#555555")
    if shape == "op" and n.get("symbol") == "topk":
        r = a / 2
        o = BEV.topk(cv, x + r, y + r, r)
        o.update(x=x, y=y, t=2 * r, h=2 * r, d=0, dx=0, dy=0, out=o["right"], on=o["center"], xmax=x + 2 * r, ymax=y + 2 * r)
        return o
    if shape == "op":   # stand-alone operator node; pos/x,y give its lower-left corner like other shapes
        r = a / 2
        o = B.op_node(cv, (x + r, y + r), n.get("symbol", "+"), r=r, color=n.get("color", "main"),
                      size=n.get("font_size", 7.0))
        o.update(x=x, y=y, t=2 * r, h=2 * r, d=0, dx=0, dy=0, out=o["right"], on=o["center"],
                 xmax=x + 2 * r, ymax=y + 2 * r)
        return o
    if shape == "trapezoid":
        return B.trapezoid(cv, x, y, a, b, kind, tag=tag, taper=n.get("taper", 0.35), narrow=n.get("narrow", "right"),
                           dashed=n.get("dashed", False))
    return B.module_box(cv, x, y, a, b, kind, tag=tag, dashed=n.get("dashed", False),
                        ec=n.get("edge_color"), depth=n.get("depth", 0.0))


def _text_wh(txt, size):
    """Text width/height in pt (no rendering needed)."""
    from matplotlib.textpath import TextPath
    lines = (txt or " ").split("\n")
    w = max(TextPath((0, 0), ln or " ", size=size).get_extents().width for ln in lines)
    return w, size * 1.25 * len(lines)


def _needs_prepass(spec):
    return any(n.get("size") == "auto" or n.get("label_pos") == "auto" for n in spec["nodes"])


def build(spec, width_in=6.875):
    """Build the canvas. Figures using auto box sizes / auto labels get a quick pre-pass that measures the
    data-units-per-point scale and every node's rectangle."""
    if _needs_prepass(spec) and not spec.get("_prepass"):
        import copy
        pre = copy.deepcopy(spec)
        pre["_prepass"] = True
        cv0 = build(pre, width_in)
        x0, _, x1, _ = cv0.extent()
        spec = copy.deepcopy(spec)
        spec["_upp"] = (x1 - x0) / (width_in * 72.0)
        spec["_rects"] = pre.get("_rects_out", {})
    style.set_theme(spec.get("theme"), spec.get("palette"))
    cv = Canvas()
    upp = spec.get("_upp")
    rects_out = {}
    sc = spec.get("scale", {})
    ch_s, sp_s = sc.get("channel", 0.18), sc.get("spatial", 0.225)
    gap = spec.get("gap", 0.9)
    fs = spec.get("font_size", style.FONT_SIZE)
    nodes = spec["nodes"]
    by_id = {}
    for n in nodes:
        if n.get("size") == "auto":          # box sized to its label
            if upp:
                tw, th = _text_wh(n.get("label", n["id"]), n.get("font_size", fs))
                pad = n.get("pad", [0.16, 0.10])
                n["_size"] = (tw * upp * 1.08 + 2 * pad[0], th * upp + 2 * pad[1], 0)
            else:
                n["_size"] = (1.6, 0.5, 0)
        else:
            n["_size"] = node_size(n, ch_s, sp_s)
        by_id[n["id"]] = n

    def vis_w(n):
        a, b, c = n["_size"]
        shape = n.get("shape", "cuboid")
        if shape == "cuboid":
            return a + B.recede(c)[0]
        if shape == "slab":
            return a + B.SLAB_K * b * B.math.cos(B.SLAB_ANGLE)
        return a

    def vis_h(n):
        a, b, c = n["_size"]
        shape = n.get("shape", "cuboid")
        if shape == "cuboid":
            return b + B.recede(c)[1]
        if shape == "slab":
            return c + B.SLAB_K * b * B.math.sin(B.SLAB_ANGLE)
        return b

    # layout containers: compute "pos" for their members (pyramid / row / column / grid)
    for L in spec.get("layouts", []):
        mem = [by_id[m] for m in L["members"]]
        x0, y0 = L.get("origin", [0.0, 0.0])
        if L.get("right_of"):             # chain: start right of an already placed node (or layout member)
            ref = by_id[L["right_of"]]
            x0 = ref["pos"][0] + vis_w(ref) + L.get("dx", 0.6)
            y0 = L["origin"][1] if "origin" in L else ref["pos"][1] + L.get("dy", 0.0)
        g = L.get("gap", 0.3)
        kind_ = L.get("type", "row")
        if kind_ == "pyramid":            # stacked upwards, centred on the first (largest) member
            W0, y = vis_w(mem[0]), y0
            for m in mem:
                m["pos"] = [x0 + (W0 - vis_w(m)) / 2 * L.get("center", 1.0), y]
                y += vis_h(m) + g
        elif kind_ == "row":
            x = x0
            H0 = max(vis_h(m) for m in mem)
            for m in mem:
                yy = y0 + ((H0 - vis_h(m)) / 2 if L.get("valign", "center") == "center" else 0)
                m["pos"] = [x, yy]
                x += vis_w(m) + g
        elif kind_ == "column":
            y = y0
            W0 = max(vis_w(m) for m in mem)
            for m in mem:
                y -= vis_h(m)
                m["pos"] = [x0 + ((W0 - vis_w(m)) / 2 if L.get("halign", "center") == "center" else 0), y]
                y -= g
        elif kind_ == "grid":
            cols = L.get("cols", 3)
            cw = max(vis_w(m) for m in mem) + g
            ch = max(vis_h(m) for m in mem) + g
            for i, m in enumerate(mem):
                r_, c_ = divmod(i, cols)
                m["pos"] = [x0 + c_ * cw, y0 - r_ * ch]

    auto = [n for n in nodes if "pos" not in n]
    rows = sorted({n.get("row", 0) for n in auto}) or [0]
    row_h = {r: max([vis_h(n) for n in auto if n.get("row", 0) == r] or [1.0]) for r in rows}
    row_gap = spec.get("row_gap", 2.4)
    row_y, acc = {}, 0.0
    for i, r in enumerate(rows):
        if i:
            acc += row_h[rows[i - 1]] / 2 + row_h[r] / 2 + row_gap
        row_y[r] = acc
    cursor = {r: 0.0 for r in rows}
    anchors, tex_cache = {}, {}
    placed_labels = []
    for n in nodes:
        r = n.get("row", 0)
        a_, b_, c_ = n["_size"]
        if "pos" in n:
            x, y = n["pos"]
        else:
            if "align" in n:
                x = anchors[n["align"]]["x"] + n.get("dx", 0.0)
            elif "x" in n:
                x = n["x"]
            else:
                x = cursor[r] + n.get("dx", 0.0)
            y = row_y[r] - vis_h(n) / 2 + n.get("dy", 0.0)
        a = draw_node(cv, n, x, y, tex_cache)
        if "pos" not in n:
            cursor[r] = max(cursor[r], a["xmax"] + gap)
        # labels
        default_pos = "below" if (r == rows[0] or n.get("shape") in ("box",)) else "above"
        if n.get("shape") in ("box", "trapezoid"):
            default_pos = "on"
        if n.get("shape") in ("op", "anchor"):
            default_pos = "none"
        pos = n.get("label_pos", default_pos)
        text = n.get("label", n["id"])
        sub = dims_label(n) if n.get("shape", "cuboid") == "cuboid" else n.get("sublabel", "")
        full = text + ("\n" + sub if sub else "")
        lines = full.count("\n") + 1
        rects_out[n["id"]] = (a["x"], a["y"], a["xmax"], a["ymax"])
        if pos == "auto":
            pos = _auto_label_pos(n, a, full, fs, upp, spec.get("_rects", {}), placed_labels)
        a["above"] = (a["top"][0], a["ymax"] + 0.15)
        if pos == "none" or not full.strip():
            pass
        elif pos == "below":
            cv.text(x + a["t"] / 2, y - 0.18, full, size=fs, va="top", role="block_label")
            a["label_bottom"] = y - 0.18 - LINE_H * lines
        elif pos == "above":
            cv.text(x + a["t"] / 2 + a["dx"] / 2, a["ymax"] + 0.15, full, size=fs, va="bottom", role="block_label")
            a["above"] = (a["top"][0], a["ymax"] + 0.15 + LINE_H * lines + 0.15)
            a["label_top"] = a["above"][1] - 0.1
        elif pos == "left":
            cv.text(x - 0.12, a["center"][1], full, size=fs, ha="right", role="block_label")
            a["side_label"] = ("left", full, fs)
        elif pos == "right":
            cv.text(a["xmax"] + 0.12, a["center"][1], full, size=fs, ha="left", role="block_label")
            a["side_label"] = ("right", full, fs)
        elif pos == "on":
            cv.text(a["on"][0], a["on"][1], full, size=n.get("font_size", fs), role="inside",
                    bold=n.get("bold", False), z=12, halo=n.get("shape") in ("slab", "cuboid", "image"))
        anchors[n["id"]] = a

    def pick(src, dst, route, fa=None, ta=None):
        A, Bq = anchors[src], anchors[dst]
        ra, rb = by_id[src].get("row", 0), by_id[dst].get("row", 0)
        if "pos" in by_id[src] or "pos" in by_id[dst]:
            ra, rb = (0, 0) if abs(A["center"][1] - Bq["center"][1]) < 0.5 else ((0, 1) if Bq["center"][1] > A["center"][1] else (1, 0))
        if fa or ta:   # explicit anchors: left right out top bottom above center on
            return A[fa or "right"], Bq[ta or "left"]
        if route == "over":
            return A["above"], Bq["top"]
        if route == "under":
            return A["bottom"], Bq["bottom"]
        if ra == rb:
            return (A["right"], Bq["left"]) if Bq["x"] > A["x"] else (A["left"], Bq["right"])
        if rb > ra:   # going up: leave from above the source label if the label sits on top
            p = A["above"] if A.get("label_top") else A["top"]
            q = Bq["bottom"]
            x0, x1 = Bq["x"], Bq["x"] + Bq["t"]
            if x0 <= p[0] <= x1:                      # land on the front face's bottom edge, vertically
                q = (p[0], Bq["y"])
            elif Bq["dx"] and x1 < p[0] <= x1 + Bq["dx"]:   # land on the side face's (slanted) bottom edge
                q = (p[0], Bq["y"] + (p[0] - x1) * Bq["dy"] / Bq["dx"])
            return p, q
        return A["bottom"], Bq["top"]

    def elbow(p, q, mode, frac=0.5):
        if mode == "hv":
            return [p, (q[0], p[1]), q]
        if mode == "vh":
            return [p, (p[0], q[1]), q]
        if mode == "vhv":
            my = p[1] + (q[1] - p[1]) * frac
            return [p, (p[0], my), (q[0], my), q]
        mx = p[0] + (q[0] - p[0]) * frac          # "hvh"
        return [p, (mx, p[1]), (mx, q[1]), q]

    for e in spec.get("edges", []):
        col, ls = EDGE_STYLE.get(e.get("style", "main"), ("main", "-"))
        color = style.color(e.get("color", col))
        p, q = pick(e["from"], e["to"], e.get("route"), e.get("from_anchor"), e.get("to_anchor"))
        if e.get("from_offset"):
            p = (p[0] + e["from_offset"][0], p[1] + e["from_offset"][1])
        if e.get("to_offset"):
            q = (q[0] + e["to_offset"][0], q[1] + e["to_offset"][1])
        rad = e.get("rad", -0.25 if e.get("route") == "over" else 0.0)
        lw = e.get("lw", style.ARROW_W)
        if e.get("connector") == "elbow":
            pts = elbow(p, q, e.get("elbow", "hvh"), e.get("frac", 0.5))
            cv.path_arrow(pts, color, lw, ls=ls)
            if e.get("label"):
                i = len(pts) // 2
                (ax_, ay_), (bx_, by_) = pts[i - 1], pts[i]
                lo = e.get("label_offset", [0, 0])
                cv.text((ax_ + bx_) / 2 + lo[0], (ay_ + by_) / 2 + 0.1 + lo[1], e["label"], size=style.FONT_SMALL,
                        color=style.legible(color), va="bottom", role="edge_label")
        elif e.get("op"):
            m = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
            o = B.op_node(cv, m, e["op"], color=color)
            horiz = abs(q[0] - p[0]) >= abs(q[1] - p[1])
            if horiz:
                a_in, a_out = (o["right"], o["left"]) if q[0] < p[0] else (o["left"], o["right"])
            else:
                a_in, a_out = (o["bottom"], o["top"]) if q[1] > p[1] else (o["top"], o["bottom"])
            cv.arrow(p, a_in, color, lw, head=False, ls=ls)
            cv.arrow(a_out, q, color, lw, ls=ls)
            if e.get("label"):
                lo = e.get("label_offset", [0, 0])
                cv.text(m[0] + lo[0], m[1] - 0.32 + lo[1], e["label"], size=style.FONT_SMALL, color=style.legible(color), va="top",
                        role="edge_label")
        else:
            cv.arrow(p, q, color, lw, rad=rad, ls=ls)
            if e.get("label"):
                mx, my = (p[0] + q[0]) / 2 + e.get("label_offset", [0, 0])[0], (p[1] + q[1]) / 2 + e.get("label_offset", [0, 0])[1]
                if rad:   # curved edge: put the label on the apex of the arc
                    mx += 0.5 * rad * (q[1] - p[1]); my -= 0.5 * rad * (q[0] - p[0])
                vertical = abs(q[1] - p[1]) > abs(q[0] - p[0])
                cv.text(mx + (0.12 if vertical else 0), my + (0 if vertical else 0.12), e["label"],
                        size=style.FONT_SMALL, color=style.legible(color), ha="left" if vertical else "center",
                        va="center" if vertical else "bottom", role="edge_label")
    for fr in spec.get("frustums", []):   # camera frustum from a point (or a node) onto a slab's top face
        tgt = anchors[fr["to"]]
        cam = tuple(fr["camera"]) if "camera" in fr else anchors[fr["from"]]["top"]
        x_, y_, t_, h_, dx_, dy_ = tgt["x"], tgt["y"], tgt["t"], tgt["h"], tgt["dx"], tgt["dy"]
        quad = [(x_, y_ + h_), (x_ + t_, y_ + h_), (x_ + t_ + dx_, y_ + h_ + dy_), (x_ + dx_, y_ + h_ + dy_)]
        BEV.frustum(cv, cam, quad, fr.get("color", "lateral"), fr.get("alpha", 0.12))
    # free-hand arrows (e.g. dashed red "refine" arrows) and free text (math annotations)
    for fa_ in spec.get("arrows", []):
        col, ls = EDGE_STYLE.get(fa_.get("style", "main"), ("main", "-"))
        color = style.color(fa_.get("color", col))
        pts = [tuple(p) for p in fa_["pts"]]
        if len(pts) == 2:
            cv.arrow(pts[0], pts[1], color, fa_.get("lw", style.ARROW_W), rad=fa_.get("rad", 0.0),
                     ls=fa_.get("ls", ls), head=fa_.get("head", True))
        else:
            cv.path_arrow(pts, color, fa_.get("lw", style.ARROW_W), ls=fa_.get("ls", ls), head=fa_.get("head", True))
    for t_ in spec.get("texts", []):
        cv.text(t_["x"], t_["y"], t_["text"], size=t_.get("size", fs), color=style.color(t_.get("color", style.INK)),
                ha=t_.get("ha", "center"), va=t_.get("va", "center"), bold=t_.get("bold", False),
                italic=t_.get("italic", False), role=t_.get("role", "annotation"), halo=t_.get("halo", False))

    from matplotlib.textpath import TextPath
    X0_, _, X1_, _ = cv.extent()
    unit_per_pt = (X1_ - X0_) / (width_in * 72.0)      # provisional scale, good enough for padding

    def members_box(members, pad):
        xs, ys = [], []
        for m in members:
            a = anchors[m]
            xs += [a["x"], a["xmax"]]
            if a.get("side_label"):     # include left/right labels in the frame
                side_, txt, size_ = a["side_label"]
                wdt = max(TextPath((0, 0), ln or " ", size=size_).get_extents().width for ln in txt.split("\n")) * unit_per_pt * 1.1
                xs.append(a["x"] - 0.12 - wdt if side_ == "left" else a["xmax"] + 0.12 + wdt)
            ys += [a.get("label_bottom", a["y"]), a.get("label_top", a["ymax"])]
        return min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad

    for g in spec.get("groups", []):
        x0, y0, x1, y1 = members_box(g["members"], 0)
        B.group_box(cv, x0, y0, x1, y1, g.get("label"), pad=g.get("pad", 0.35),
                    label_pos=g.get("label_pos", "top-left"))
    # panels: titled dashed frames (YOLOP / HybridNets / BEVFormer style)
    panels = {}
    for pnl in spec.get("panels", []):
        if "rect" in pnl:
            x0, y0, x1, y1 = pnl["rect"]
        else:
            x0, y0, x1, y1 = members_box(pnl["members"], pnl.get("pad", 0.35))
            if pnl.get("title"):
                if pnl.get("title_pos", "top") == "bottom":
                    y0 -= LINE_H + 0.2
                else:
                    y1 += LINE_H + 0.2
        x0 -= pnl.get("pad_left", 0); x1 += pnl.get("pad_right", 0)
        y0 -= pnl.get("pad_bottom", 0); y1 += pnl.get("pad_top", 0)
        panels[pnl.get("id", str(len(panels)))] = (x0, y0, x1, y1)
        ls = {"dashed": "--", "dotted": ":", "solid": "-"}[pnl.get("style", "dashed")]
        ec = style.color(pnl.get("color", style.PANEL["color"]))
        cv.rbox(x0, y0, x1 - x0, y1 - y0, pnl.get("fill", style.PANEL["fill"]), ec, style.PANEL_W, 0.05, ls=ls,
                r=pnl.get("radius", 0.2),
                alpha=pnl.get("fill_alpha", 1.0))
        if pnl.get("title"):
            bottom = pnl.get("title_pos", "top") == "bottom"
            cv.text((x0 + x1) / 2, (y0 + 0.12) if bottom else (y1 - 0.12), pnl["title"],
                    size=pnl.get("title_size", fs + 0.5), bold=True, va="bottom" if bottom else "top", role="title")
        if pnl.get("repeat"):          # "× 6" next to a repeated block (BEVFormer / Sparse4D style)
            cv.text(x1 + 0.12, y0 + 0.15, pnl["repeat"], size=fs + 0.5, ha="left", va="bottom", role="annotation")
    BX0, BY0, BX1, BY1 = cv.extent()
    # brackets: at least as wide as their label, and never overlapping each other (split at the midpoint)
    brs = []
    for br in spec.get("brackets", []):   # |---- label ----| section markers (UniAD style), one common baseline
        if "members" in br:
            xs = [anchors[m]["x"] for m in br["members"]] + [anchors[m]["xmax"] for m in br["members"]]
            bx0, bx1 = min(xs) - br.get("pad", 0.2), max(xs) + br.get("pad", 0.2)
        else:
            bx0, bx1 = br["x0"], br["x1"]
        tw, _ = _text_wh(br["label"], fs + 0.5)
        half = tw * (upp or (BX1 - BX0) / (width_in * 72.0)) / 2 + 0.15
        if bx1 - bx0 < 2 * half + 0.6:
            mx = (bx0 + bx1) / 2
            bx0, bx1 = mx - half - 0.3, mx + half + 0.3
        brs.append([bx0, bx1, half, br])
    brs.sort(key=lambda t: t[0])
    for i in range(1, len(brs)):
        if brs[i][0] < brs[i - 1][1] + 0.15:
            cut = (brs[i][0] + brs[i - 1][1]) / 2
            brs[i - 1][1], brs[i][0] = cut - 0.08, cut + 0.08
    for bx0, bx1, half, br in brs:
        by = br.get("y", BY0 - 0.55)
        col = style.color(br.get("color", "#444444"))
        mx = (bx0 + bx1) / 2
        half = min(half, (bx1 - bx0) / 2 - 0.1)
        cv.line([(bx0, by + 0.15), (bx0, by), (mx - half, by)], col, 0.7, z=3)
        cv.line([(mx + half, by), (bx1, by), (bx1, by + 0.15)], col, 0.7, z=3)
        cv.text(mx, by, br["label"], size=fs + 0.5, role="caption")
    for zm in spec.get("zooms", []):   # dashed lines from a node to the panel that details it
        a = anchors[zm["from"]]
        x0, y0, x1, y1 = panels[zm["to"]]
        col = style.color(zm.get("color", "#E5A800"))
        for (sx, sy), (tx, ty) in (((a["xmax"], a["ymax"]), (x0, y1 - 0.25)), ((a["xmax"], a["y"]), (x0, y0 + 0.25))):
            cv.line([(sx, sy), (tx, ty)], col, 0.6, z=0.3, ls="--")
    # bottom caption band with (a) (b) (c) labels (CLRNet style)
    bands = [p for p in spec.get("panels", []) if p.get("caption")]
    if bands:
        X0, Y0, X1, Y1 = cv.extent()
        by = Y0 - 0.25 - 0.45
        band_col = style.color(spec.get("band_color", style.PANEL["band"]))
        for pnl in bands:
            x0, y0, x1, y1 = panels[pnl.get("id")]
            if spec.get("band", True):
                cv.poly([(x0, by), (x1, by), (x1, by + 0.42), (x0, by + 0.42)], band_col, None, 0, 0.2)
            cv.text((x0 + x1) / 2, by + 0.21, pnl["caption"], size=fs, role="caption")
    if spec.get("op_legend"):
        X0, Y0, X1, Y1 = cv.extent()
        lx, ly = X0, Y1 + 0.2
        for sym, name in spec["op_legend"].items():
            B.op_node(cv, (lx + 0.2, ly), sym, r=0.17, color="main", size=6)
            cv.text(lx + 0.45, ly, "→ " + name, size=style.FONT_SMALL, ha="left", role="legend")
            ly -= 0.45
    if spec.get("legend"):
        x0, y0, x1, y1 = cv.extent()
        unit_per_pt = (x1 - x0) / (width_in * 72.0)          # provisional scale (text excluded)
        from matplotlib.textpath import TextPath
        lx, ly = x0, y0 - 1.0 - 0.6 * spec.get("legend_drop", 1.0)
        for kind, name in spec["legend"].items():
            B.cuboid(cv, lx, ly, 0.22, 0.32, 0.35, kind)
            cv.text(lx + 0.55, ly + 0.2, name, size=style.FONT_SMALL, ha="left", role="legend")
            w_pt = TextPath((0, 0), name, size=style.FONT_SMALL).get_extents().width
            lx += 0.55 + w_pt * unit_per_pt * 1.15 + 0.45
    spec["_rects_out"] = rects_out
    return cv


def _auto_label_pos(n, a, full, fs, upp, rects, placed):
    """Pick the first candidate position whose estimated text box hits no other node and no placed label."""
    if not upp:
        return "below"
    tw, th = _text_wh(full, fs)
    w, h = tw * upp * 1.05, th * upp
    cx_b, cx_t, cy = a["x"] + a["t"] / 2, a["x"] + a["t"] / 2 + a["dx"] / 2, a["center"][1]
    cands = {"below": (cx_b - w / 2, a["y"] - 0.18 - h, cx_b + w / 2, a["y"] - 0.18),
             "right": (a["xmax"] + 0.12, cy - h / 2, a["xmax"] + 0.12 + w, cy + h / 2),
             "left": (a["x"] - 0.12 - w, cy - h / 2, a["x"] - 0.12, cy + h / 2),
             "above": (cx_t - w / 2, a["ymax"] + 0.15, cx_t + w / 2, a["ymax"] + 0.15 + h)}
    order = n.get("label_order", ["below", "right", "left", "above"])

    def hit(b):
        for k, rr in rects.items():
            if k != n["id"] and min(b[2], rr[2]) - max(b[0], rr[0]) > 0.02 and min(b[3], rr[3]) - max(b[1], rr[1]) > 0.02:
                return True
        return any(min(b[2], p[2]) - max(b[0], p[0]) > 0 and min(b[3], p[3]) - max(b[1], p[1]) > 0 for p in placed)

    for c in order:
        if not hit(cands[c]):
            placed.append(cands[c])
            return c
    placed.append(cands[order[0]])
    return order[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True, help="output stem, e.g. out/arch")
    ap.add_argument("--venue", default=None)
    ap.add_argument("--family", default=None, choices=["sans", "serif"])
    ap.add_argument("--tikz", action="store_true", help="also write a standalone .tex")
    ap.add_argument("--grid", action="store_true", help="also write <out>_grid.png with data-coordinate grid (for placing pos/texts/arrows)")
    a = ap.parse_args()
    spec = json.load(open(a.spec, encoding="utf-8"))
    venue = a.venue or spec.get("venue", "cvpr-full")
    family = a.family or spec.get("family") or style.default_family(venue)
    width = spec.get("width_in") or style.VENUE_WIDTHS[venue]
    # Text keeps its pt size while blocks scale with the width, so narrow venues can make neighbouring
    # labels collide. Widen the gaps automatically (up to 5 tries) instead of shrinking the fonts.
    import copy
    gap, row_gap = spec.get("gap", 0.9), spec.get("row_gap", 2.4)
    for attempt in range(3):
        s = copy.deepcopy(spec)
        s["gap"], s["row_gap"] = gap, row_gap
        cv = build(s, width)
        lay = export.render(cv, a.out, venue=venue, family=family, width_in=width)
        labels = [t["bbox"] for t in lay["texts"] if t["role"] in ("block_label", "edge_label", "group")]
        clash = any(min(p[2], q[2]) - max(p[0], q[0]) > 0.5 and min(p[3], q[3]) - max(p[1], q[1]) > 0.5
                    for i, p in enumerate(labels) for q in labels[i + 1:])
        if not clash or spec.get("auto_gap") is False:
            break
        if attempt == 2:
            print("WARNING: labels still collide. The figure is too dense for this width: hide dims on some "
                  "blocks (\"dims\": false), use \"font_size\": 6, drop the legend, merge stages, or use a wider venue.")
            break
        gap, row_gap = gap * 1.25, row_gap * 1.1
        print(f"labels collide -> retry with gap={gap:.2f}, row_gap={row_gap:.2f}")
    if a.tikz:
        tikz.emit(cv, a.out + ".tex", lay["width_in"], lay["extent"], family)
        print("saved", a.out + ".tex")
    if a.grid:
        export.grid_preview(cv, a.out + "_grid", venue=venue, family=family, width_in=width)


if __name__ == "__main__":
    main()
