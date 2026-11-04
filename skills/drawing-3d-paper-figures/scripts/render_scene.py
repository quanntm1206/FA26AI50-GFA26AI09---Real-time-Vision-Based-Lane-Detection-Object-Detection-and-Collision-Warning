#!/usr/bin/env python3
"""Render an isometric ADAS teaser scene (Figure 1 style) from a JSON spec.

Usage: python scripts/render_scene.py --spec assets/examples/adas_teaser_fcw_ldw.json --out out/teaser [--venue ...]
See references/spec_schema.md ("Scene spec") for every field.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figkit import Canvas, style, export, tikz  # noqa: E402
from figkit import scene as S  # noqa: E402
from figkit.iso import iso  # noqa: E402


def _text_wh(txt, size):
    from matplotlib.textpath import TextPath
    lines = (txt or ' ').split('\n')
    return max(TextPath((0, 0), ln or ' ', size=size).get_extents().width for ln in lines), size * 1.25 * len(lines)


def build(spec, width_in=3.25):
    style.set_theme(spec.get("theme"), spec.get("palette"))
    cv = Canvas()
    lanes, lw, ys = spec.get("lanes", 3), spec.get("lane_width", 3.5), spec.get("y_scale", 0.45)
    length = spec.get("length", 45.0)
    ego = spec.get("ego", {"lane": 1})
    ego_len = 4.5 * ys
    y_front = 0.0                        # ego front bumper at y = 0, scene ahead is y < 0
    y0, y1 = ego_len + 2.0, -length * ys
    S.road(cv, lanes, lw, y0, y1)
    lane_c = lambda i: (i + 0.5) * lw   # noqa: E731
    ex = lane_c(ego.get("lane", 1)) + ego.get("offset", 0.0)
    fs = spec.get("font_size", style.FONT_SIZE)
    labels = []

    # floor overlays: frustum, corridor, warning zones
    if spec.get("frustum", True):
        far = spec.get("frustum_range", 26.0) * ys
        half = far * spec.get("frustum_half_angle_tan", 0.32)
        S._floor(cv, [(ex, y_front), (ex - half, -far), (ex + half, -far)], spec.get("frustum_color", "#7FB3E6"), 0.10, z=0.15)
        for sx in (-half, half):
            cv.line([iso(ex, y_front, 0.002), iso(ex + sx, -far, 0.002)], "#4E79A7", 0.5, z=0.16, ls="--")
    if spec.get("corridor", True):
        cl, cr = ex - 1.25, ex + 1.25
        d = spec.get("corridor_range", 28.0) * ys
        S._floor(cv, [(cl, y_front), (cr, y_front), (cr, -d), (cl, -d)], "#3CB44B", 0.22, z=0.17)
    fcw = spec.get("fcw")
    if fcw:
        a, b = fcw.get("range", [2.0, 14.0])
        S._floor(cv, [(ex - 1.5, -a * ys), (ex + 1.5, -a * ys), (ex + 1.5, -b * ys), (ex - 1.5, -b * ys)], "#E53935", 0.28, z=0.18)
        labels.append(dict(at=(ex - 1.5, -(a + b) / 2 * ys, 0), text=fcw.get("label", "FCW zone"), color="#C62828",
                           pref="label_offset" in fcw, off=fcw.get("label_offset", [-0.6, 0.3])))
    ldw = spec.get("ldw")
    if ldw:
        side = ldw.get("side", "left")
        xl = (ego.get("lane", 1) + (0 if side == "left" else 1)) * lw
        a, b = ldw.get("range", [-3.0, 10.0])
        S._floor(cv, [(xl - 0.35, -a * ys), (xl + 0.35, -a * ys), (xl + 0.35, -b * ys), (xl - 0.35, -b * ys)], "#FDD835", 0.75, z=0.19)
        labels.append(dict(at=(xl, -b * ys, 0), text=ldw.get("label", "LDW"), color="#8D6E00", pref="label_offset" in ldw, off=ldw.get("label_offset", [-0.8, 0.3])))

    # vehicles (far first), with optional 3D boxes and distance / TTC annotations
    vs = sorted(spec.get("vehicles", []), key=lambda v: -v["dist"])
    obst = []
    fps = {}
    for v in vs:
        xc = lane_c(v.get("lane", 1)) + v.get("offset", 0.0)
        yr = -v["dist"] * ys
        fake = dict(x0=xc - 1.0, y0=yr - 4.5 * ys, x1=xc + 1.0, y1=yr, h=1.5)
        if v.get("box3d", True):
            S.box3d(cv, fake, v.get("box_color", "#FFC400"), before=True)
        fp = S.vehicle(cv, xc, yr, v.get("type", "car"), v.get("color", "#2E86AB"), ys)
        if v.get("box3d", True):
            S.box3d(cv, fp, v.get("box_color", "#FFC400"))
        if v.get("motion"):         # lateral manoeuvre (cut-in / lane change): floor arrow toward the target lane
            tgt = lane_c(v["motion"]["to_lane"]) if isinstance(v["motion"], dict) else xc + (-lw if v["motion"] == "left" else lw)
            ahead = (v["motion"].get("ahead", 5.0) if isinstance(v["motion"], dict) else 5.0) * ys
            S.floor_arrow(cv, xc, fp["y0"] - 0.1, tgt, fp["y0"] - 0.1 - ahead, color=v.get("motion_color", "#E53935"),
                          width=0.07, head=0.45, both=False, z=0.44)
        fps[v.get("id", str(len(fps)))] = (fp, v)
        obst.append(_screen_box(fp))
    # ego car last (nearest)
    efp = S.vehicle(cv, ex, ego_len, "car", ego.get("color", "#F94FA0"), ys)
    obst.append(_screen_box(efp))
    cam = iso(ex, 0.3 * ego_len, 1.5)
    cv.circle(cam, 0.12, "#1B1D21", "white", 0.6, z=50)

    for vid, (fp, v) in fps.items():
        if v.get("distance"):
            S.floor_arrow(cv, fp["xc"] + 1.25, 0.0, fp["xc"] + 1.25, fp["y1"] + 0.05, color="#222222", z=0.45)
            labels.append(dict(at=(fp["xc"] + 1.3, fp["y1"] / 2, 0), text=v["distance"], color="#222222",
                               pref="distance_offset" in v, off=v.get("distance_offset", [0.6, 0.0])))
        if v.get("label"):
            labels.append(dict(at=((fp["x0"] + fp["x1"]) / 2, fp["y0"], fp["h"] + 0.4), text=v["label"],
                               color=v.get("label_color", "#222222"), pref="label_offset" in v, off=v.get("label_offset", [0, 0.25])))
        if v.get("ttc"):
            labels.append(dict(at=((fp["x0"] + fp["x1"]) / 2, (fp["y0"] + fp["y1"]) / 2, fp["h"] + 0.5), text=v["ttc"],
                               color="#FFFFFF", box="#E53935", pref="ttc_offset" in v, off=v.get("ttc_offset", [1.2, 0.7])))
    labels.append(dict(at=(ex, ego_len, 0.0), text=ego.get("label", "Ego vehicle\n(phone camera)"), color="#222222",
                       pref="label_offset" in ego, off=ego.get("label_offset", [-1.2, -0.6])))
    for c in spec.get("callouts", []):
        if "at" not in c:           # {"lane": i, "dist": m, "z": h} is easier than raw coordinates
            c = dict(c, at=[lane_c(c.get("lane", 1)) + c.get("lane_offset", 0.0), -c.get("dist", 0.0) * ys, c.get("z", 0.0)])
        labels.append(dict(at=tuple(c["at"]) + ((0,) if len(c["at"]) == 2 else ()), pref=bool(c.get("offset")), text=c["text"], color=c.get("color", "#222222"),
                       off=c.get("offset", [0, 0.5])))
    for L in labels:                    # an explicit *_offset is a strong preference, not just the first candidate
        L.setdefault("pref", False)

    # labels: measured text, placed at the first candidate offset that hits no other label or vehicle.
    # The scale (data units per pt) depends on the label boxes themselves, so iterate until it is stable.
    X0, Y0, X1, Y1 = cv.extent()
    upp = (X1 - X0) / (width_in * 72.0)
    for _ in range(4):
        plan = _place_labels(labels, obst, upp, fs)
        xs = [X0, X1] + [b[0] for *_, b in plan] + [b[2] for *_, b in plan]
        new_upp = (max(xs) - min(xs)) / (width_in * 72.0)
        if abs(new_upp - upp) < 0.02 * upp:
            break
        upp = new_upp
    for L, (ox, oy, tx, ty, ha, bb) in zip(labels, plan):
        X, Y = iso(*L["at"])
        if abs(ox) + abs(oy) > 0.3:
            ex_, ey_ = _leader_end(bb, ha, tx, ty, Y)
            cv.line([(X, Y), (ex_, ey_)], "#555555", 0.5, z=40)
            cv.circle((X, Y), 0.05, "#555555", None, z=40)
        if L.get("box"):
            cv.rbox(bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1], L["box"], None, 0, 41, r=0.08)
            cv.text((bb[0] + bb[2]) / 2, ty, L["text"], size=fs, color=L["color"], bold=True, z=42, role="inside")
            cv.poly([(bb[0], bb[1]), (bb[2], bb[1]), (bb[2], bb[3]), (bb[0], bb[3])], None, None, 0, 40, tag="face:tag")
        else:
            cv.text(tx, ty, L["text"], size=fs, color=style.color(L["color"]), ha=ha, halo=True, z=42, role="label")
    if spec.get("title"):
        x0, y0_, x1, y1_ = cv.extent()
        cv.text((x0 + x1) / 2, y1_ + 0.3, spec["title"], size=fs + 1, bold=True, va="bottom", role="title")
    return cv


CANDS = ((1.4, 0.7), (1.4, -0.7), (-1.4, 0.7), (-1.4, -0.7), (0, 1.0), (0, -1.0), (2.2, 0), (-2.2, 0),
         (2.0, 1.4), (-2.0, 1.4), (2.0, -1.4), (-2.0, -1.4), (3.0, 0.6), (-3.0, 0.6), (3.0, -0.6), (-3.0, -0.6))


def _place_labels(labels, obst, upp, fs):
    placed, plan = list(obst), []
    for L in labels:
        X, Y = iso(*L["at"])
        tw, th = _text_wh(L["text"], fs)
        w, h = tw * upp * 1.08 + (0.2 if L.get("box") else 0.05), th * upp + (0.12 if L.get("box") else 0.04)
        best, best_cost = None, None
        for k, (ox, oy) in enumerate([tuple(L["off"])] + list(CANDS)):
            tx, ty = X + ox, Y + oy
            ha = "left" if ox > 0.2 else ("right" if ox < -0.2 else "center")
            bx0 = tx if ha == "left" else (tx - w if ha == "right" else tx - w / 2)
            bb = (bx0, ty - h / 2, bx0 + w, ty + h / 2)
            cost = sum(max(0, min(bb[2], p[2]) - max(bb[0], p[0])) * max(0, min(bb[3], p[3]) - max(bb[1], p[1]))
                       for p in placed) * 10 + 0.01 * k          # overlap area first, then preference order
            for p in placed[len(obst):]:                          # overlapping another LABEL is much worse
                if min(bb[2], p[2]) > max(bb[0], p[0]) and min(bb[3], p[3]) > max(bb[1], p[1]):
                    cost += 1000
            # the label must read as belonging to its anchor: stay close, and neither the leader line nor the
            # label may sit on / next to a different vehicle (owner = the obstacle that contains the anchor)
            lead = ((X, Y), _leader_end(bb, ha, tx, ty, Y))
            for p in obst:
                if p[0] <= X <= p[2] and p[1] <= Y <= p[3]:
                    continue
                if _seg_hits_box(lead, p):
                    cost += 40
                g = 0.25                                               # "next to another vehicle" margin
                if min(bb[2], p[2] + g) > max(bb[0], p[0] - g) and min(bb[3], p[3] + g) > max(bb[1], p[1] - g):
                    cost += 15
            cost += 0.6 * (ox * ox + oy * oy) ** 0.5
            if L.get("pref") and k > 0:
                cost += 25
            if best_cost is None or cost < best_cost:
                best, best_cost = (ox, oy, tx, ty, ha, bb), cost
        placed.append(best[5])
        plan.append(best)
    return plan


def _leader_end(bb, ha, tx, ty, Y):
    """Leader lines stop at the text box edge (left/right edge, or top/bottom edge for centred text)."""
    if ha == "left":
        return bb[0], ty
    if ha == "right":
        return bb[2], ty
    return tx, (bb[1] if Y < ty else bb[3])


def _seg_hits_box(seg, b, n=12):
    (x0, y0), (x1, y1) = seg
    for k in range(1, n):
        t = k / n
        x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        if b[0] < x < b[2] and b[1] < y < b[3]:
            return True
    return False


def _screen_box(fp):
    pts = [iso(x, y, z) for x in (fp["x0"], fp["x1"]) for y in (fp["y0"], fp["y1"]) for z in (0, fp["h"])]
    return (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--venue", default=None)
    ap.add_argument("--family", default=None, choices=["sans", "serif"])
    ap.add_argument("--tikz", action="store_true")
    a = ap.parse_args()
    spec = json.load(open(a.spec, encoding="utf-8"))
    venue = a.venue or spec.get("venue", "cvpr-col")
    family = a.family or spec.get("family") or style.default_family(venue)
    width = spec.get("width_in") or style.VENUE_WIDTHS[venue]
    cv = build(spec, width)
    lay = export.render(cv, a.out, venue=venue, family=family, width_in=width)
    if a.tikz:
        tikz.emit(cv, a.out + ".tex", lay["width_in"], lay["extent"], family)


if __name__ == "__main__":
    main()
