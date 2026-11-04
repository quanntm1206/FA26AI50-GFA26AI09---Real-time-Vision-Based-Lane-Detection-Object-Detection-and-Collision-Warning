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

EDGE_STYLE = {"main": ("main", "-"), "lateral": ("lateral", "-"), "skip": ("skip", "--"),
              "optional": ("skip", "--"), "highlight": ("highlight", "-"), "accent": ("accent", "-")}


def dims_label(n):
    if n.get("sublabel") is not None:
        return n["sublabel"]
    if n.get("dims", True) and all(k in n for k in ("C", "H", "W")):
        return f"{n['C']}×{n['H']}×{n['W']}"
    return ""


def build(spec, width_in=6.875):
    style.set_palette(spec.get("palette", "light"))
    cv = Canvas()
    sc = spec.get("scale", {})
    ch_s, sp_s = sc.get("channel", 0.18), sc.get("spatial", 0.225)
    gap = spec.get("gap", 0.9)
    nodes = spec["nodes"]
    by_id = {}
    # sizes
    for n in nodes:
        if "size" in n:
            t, h, d = n["size"]
        else:
            t, h, d = B.thickness(n["C"], ch_s), B.side(n["H"], sp_s), B.side(n["W"], sp_s)
        n["_size"] = (t, h, d)
        by_id[n["id"]] = n
    rows = sorted({n.get("row", 0) for n in nodes})
    row_h = {r: max(by_id[n["id"]]["_size"][1] + B.recede(by_id[n["id"]]["_size"][2])[1]
                    for n in nodes if n.get("row", 0) == r) for r in rows}
    row_gap = spec.get("row_gap", 2.4)
    row_y, acc = {}, 0.0
    for i, r in enumerate(rows):
        if i:
            acc += row_h[rows[i - 1]] / 2 + row_h[r] / 2 + row_gap
        row_y[r] = acc
    # x placement
    cursor = {r: 0.0 for r in rows}
    anchors = {}
    for n in nodes:
        r = n.get("row", 0)
        t, h, d = n["_size"]
        if "align" in n:
            x = anchors[n["align"]]["x"] + n.get("dx", 0.0)
        elif "x" in n:
            x = n["x"]
        else:
            x = cursor[r] + n.get("dx", 0.0)
        y = row_y[r] - h / 2 + n.get("dy", 0.0)
        a = B.cuboid(cv, x, y, t, h, d, n.get("kind", "neutral"), tag="block:" + n["id"],
                     ls="--" if n.get("dashed") else "-")
        cursor[r] = max(cursor[r], x + t + a["dx"] + gap)
        # labels
        pos = n.get("label_pos", "below" if r == rows[0] else "above")
        text = n.get("label", n["id"])
        sub = dims_label(n)
        full = text + ("\n" + sub if sub else "")
        if pos == "below":
            cv.text(x + t / 2, y - 0.18, full, size=spec.get("font_size", style.FONT_SIZE), va="top",
                    role="block_label")
            a["above"] = (a["top"][0], a["ymax"] + 0.15)
        else:
            cv.text(x + t / 2 + a["dx"] / 2, a["ymax"] + 0.15, full, size=spec.get("font_size", style.FONT_SIZE),
                    va="bottom", role="block_label")
            a["above"] = (a["top"][0], a["ymax"] + 0.15 + 0.32 * (2 if sub else 1) + 0.15)
            a["label_top"] = a["above"][1] - 0.1
        anchors[n["id"]] = a

    def pick(src, dst, route, fa=None, ta=None):
        A, Bq = anchors[src], anchors[dst]
        ra, rb = by_id[src].get("row", 0), by_id[dst].get("row", 0)
        if fa or ta:   # explicit anchors: left right top bottom above center out (outer side edge)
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
            elif x1 < p[0] <= x1 + Bq["dx"]:          # land on the side face's (slanted) bottom edge
                q = (p[0], Bq["y"] + (p[0] - x1) * Bq["dy"] / Bq["dx"])
            return p, q
        p, q = A["bottom"], Bq["top"]
        return p, q

    for e in spec.get("edges", []):
        col, ls = EDGE_STYLE.get(e.get("style", "main"), ("main", "-"))
        color = style.color(e.get("color", col))
        p, q = pick(e["from"], e["to"], e.get("route"), e.get("from_anchor"), e.get("to_anchor"))
        rad = e.get("rad", -0.25 if e.get("route") == "over" else 0.0)
        if e.get("op"):
            m = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
            o = B.op_node(cv, m, e["op"], color=color)
            horiz = abs(q[0] - p[0]) >= abs(q[1] - p[1])
            if horiz:
                a_in, a_out = (o["right"], o["left"]) if q[0] < p[0] else (o["left"], o["right"])
            else:
                a_in, a_out = (o["bottom"], o["top"]) if q[1] > p[1] else (o["top"], o["bottom"])
            cv.arrow(p, a_in, color, style.ARROW_W, head=False, ls=ls)
            cv.arrow(a_out, q, color, style.ARROW_W, ls=ls)
            if e.get("label"):
                cv.text(m[0], m[1] - 0.32, e["label"], size=style.FONT_SMALL, color=color, va="top", role="edge_label")
        else:
            cv.arrow(p, q, color, style.ARROW_W, rad=rad, ls=ls)
            if e.get("label"):
                mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
                vertical = abs(q[1] - p[1]) > abs(q[0] - p[0])
                cv.text(mx + (0.12 if vertical else 0), my + (0 if vertical else 0.12), e["label"],
                        size=style.FONT_SMALL, color=color, ha="left" if vertical else "center",
                        va="center" if vertical else "bottom", role="edge_label")
    for g in spec.get("groups", []):
        xs, ys = [], []
        for m in g["members"]:
            a = anchors[m]
            xs += [a["x"], a["xmax"]]; ys += [a["y"], a.get("label_top", a["ymax"])]
        B.group_box(cv, min(xs), min(ys), max(xs), max(ys), g.get("label"), pad=g.get("pad", 0.35),
                    label_pos=g.get("label_pos", "top-left"))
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
    return cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True, help="output stem, e.g. out/arch")
    ap.add_argument("--venue", default=None)
    ap.add_argument("--family", default=None, choices=["sans", "serif"])
    ap.add_argument("--tikz", action="store_true", help="also write a standalone .tex")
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


if __name__ == "__main__":
    main()
