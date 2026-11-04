#!/usr/bin/env python3
"""Render an isometric system-pipeline figure from a JSON spec.

Usage:
  python scripts/render_pipeline.py --spec assets/examples/adas_phone_pipeline.json --out out/pipe \
      [--venue cvpr-full] [--family sans|serif] [--tikz]
See references/spec_schema.md for the spec format.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figkit import Canvas, style, export, tikz  # noqa: E402
from figkit import iso as I  # noqa: E402
from figkit.icons import ICONS  # noqa: E402


def build(spec):
    style.set_theme(spec.get("theme"), spec.get("palette"))
    cv = Canvas()
    ph = spec.get("platform_height", 0.25)
    plats = {}
    for i, p in enumerate(spec["platforms"]):
        p.setdefault("x", i * 4.2)
        p.setdefault("y", 0.0)
        p.setdefault("w", 3.2)
        p.setdefault("l", 4.0)
        p.setdefault("color", style.PLATFORM_COLORS[i % len(style.PLATFORM_COLORS)])
        plats[p["id"]] = p
        I.shadow(cv, p["x"], p["y"], 0, p["w"], p["l"])
        I.box(cv, p["x"], p["y"], 0, p["w"], p["l"], ph, p["color"], z_order=0.1 + 0.001 * i)
        if p.get("texture"):       # e.g. a road tile on the platform top
            from figkit import textures as T
            o = I.iso(p["x"], p["y"] + p["l"], ph + 0.001)
            pu, pv = I.iso(p["x"] + p["w"], p["y"] + p["l"], ph + 0.001), I.iso(p["x"], p["y"], ph + 0.001)
            cv.image(T.make(p["texture"]), o, (pu[0] - o[0], pu[1] - o[1]), (pv[0] - o[0], pv[1] - o[1]), z=0.12 + 0.001 * i)
    top = ph
    # nodes
    info = {}
    order = sorted(spec["nodes"], key=lambda n: (plats[n["platform"]]["x"] + n["at"][0]) +
                   (plats[n["platform"]]["y"] + n["at"][1]))
    for n in order:
        p = plats[n["platform"]]
        x, y = p["x"] + n["at"][0], p["y"] + n["at"][1]
        fn = ICONS[n["type"]]
        kw = {k: v for k, v in n.get("params", {}).items()}
        if n.get("screen"):        # texture shown on a phone / monitor screen (or on frame cards)
            from figkit import textures as T
            kw["img" if n["type"] == "frames" else "screen_img"] = T.make(n["screen"])
        if "color" in n:
            kw["color"] = n["color"]
            if n["color"] in style.KIND_COLORS:
                cv.use_kind(n["color"])
        i0 = len(cv.items)
        info[n["id"]] = fn(cv, x, y, top, **kw)
        pts = [q for it in cv.items[i0:] if it["t"] == "poly" for q in it["pts"]]
        for it in cv.items[i0:]:
            if it["t"] == "image":
                (ox, oy), (ux, uy), (vx, vy) = it["o"], it["u"], it["v"]
                pts += [(ox, oy), (ox + ux, oy + uy), (ox + vx, oy + vy), (ox + ux + vx, oy + uy + vy)]
        bb = (min(q[0] for q in pts), min(q[1] for q in pts), max(q[0] for q in pts), max(q[1] for q in pts))
        info[n["id"]]["bbox"] = bb
        # invisible footprint of the whole icon, recorded in layout.json for the overlap check
        cv.poly([(bb[0], bb[1]), (bb[2], bb[1]), (bb[2], bb[3]), (bb[0], bb[3])], None, None, 0, 0.0,
                tag="icon:" + n["id"])
        info[n["id"]]["node"] = n
    # flows (flat arrows on the shared top plane, under the icons)
    for f in spec.get("flows", []):
        a, b = info[f["from"]], info[f["to"]]
        dx, dy = b["cx"] - a["cx"], b["cy"] - a["cy"]
        L = math.hypot(dx, dy)
        ux, uy = dx / L, dy / L
        ra, rb = f.get("start_pad", a["r"]), f.get("end_pad", b["r"])
        p0 = (a["cx"] + ux * ra, a["cy"] + uy * ra)
        p1 = (b["cx"] - ux * rb, b["cy"] - uy * rb)
        I.arrow_on_plane(cv, p0, p1, top + 0.002, color=f.get("color", "main"),
                         width=f.get("width", 0.045), zo=0.5)
        if f.get("label"):
            mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
            I.plane_label(cv, mx, my + 0.32, top + 0.003, f["label"], size=f.get("size", style.FONT_SMALL))
    # node labels: flat, screen-aligned, placed beside the icon's screen bounding box
    gap = spec.get("label_gap", 0.12)
    for nid, d in info.items():
        n = d["node"]
        if not n.get("label"):
            continue
        X0, Y0, X1, Y1 = d["bbox"]
        dx, dy = n.get("label_offset", [0, 0])
        if n.get("label_side") == "plane":   # decal on the platform, in front (+y) of the icon
            it = I.plane_label(cv, d["cx"] + dx, d.get("front", d["cy"] + d["r"]) + 0.2 + dy, top + 0.003,
                               n["label"].replace("\n", " "), size=n.get("size", style.FONT_SMALL + 0.5),
                               color=style.color(n.get("label_color", "#33363D")))
            cv.items[-1]["z"] = 0.6          # on the floor: above platform/arrows, below every icon
            continue
        x_, y_, ha, va = {"top": ((X0 + X1) / 2, Y1 + gap, "center", "bottom"),
                          "below": ((X0 + X1) / 2, Y0 - gap, "center", "top"),
                          "left": (X0 - gap, (Y0 + Y1) / 2, "right", "center"),
                          "right": (X1 + gap, (Y0 + Y1) / 2, "left", "center")}[n.get("label_side", "top")]
        cv.text(x_ + dx, y_ + dy, n["label"], size=n.get("size", style.FONT_SIZE), ha=ha, va=va,
                color=style.color(n.get("label_color", style.INK)), halo=True, role="label", z=20)
    for note in spec.get("notes", []):
        p = plats[note["platform"]]
        x, y = p["x"] + note["at"][0], p["y"] + note["at"][1]
        if note.get("on_plane", True):
            I.plane_label(cv, x, y, top + 0.003, note["text"], size=note.get("size", style.FONT_SMALL))
        else:
            I.flat_label(cv, x, y, top + note.get("z", 0.3), note["text"], size=note.get("size", style.FONT_SMALL),
                         color=style.color(note.get("color", "#4A5560")))
    # stage titles: one horizontal row above the whole scene
    x0, y0, x1, y1 = cv.extent()
    ty = y1 + spec.get("title_gap", 0.7)   # extent ignores text height, so leave room for labels
    for p in spec["platforms"]:
        if p.get("title"):
            X, _ = I.iso(p["x"] + p["w"] / 2, p["y"] + p["l"] / 2, 0)
            cv.text(X, ty, p["title"], size=spec.get("title_size", 8.0), bold=True, va="bottom", role="title")
    return cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--venue", default=None)
    ap.add_argument("--family", default=None, choices=["sans", "serif"])
    ap.add_argument("--tikz", action="store_true")
    a = ap.parse_args()
    spec = json.load(open(a.spec, encoding="utf-8"))
    venue = a.venue or spec.get("venue", "cvpr-full")
    family = a.family or spec.get("family") or style.default_family(venue)
    cv = build(spec)
    lay = export.render(cv, a.out, venue=venue, family=family, width_in=spec.get("width_in"))
    if a.tikz:
        tikz.emit(cv, a.out + ".tex", lay["width_in"], lay["extent"], family)
        print("saved", a.out + ".tex")


if __name__ == "__main__":
    main()
