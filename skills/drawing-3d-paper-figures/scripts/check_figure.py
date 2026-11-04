#!/usr/bin/env python3
"""Automatic quality gate for a rendered figure (stem.pdf / stem.png / stem.layout.json).

Usage: python scripts/check_figure.py out/arch [--venue cvpr-full] [--json]
Exit code 0 = no FAIL (WARNs allowed), 1 = at least one FAIL.
Dependency-free apart from numpy and Pillow (both preinstalled in Claude sandboxes).
"""
import argparse
import json
import os
import re
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figkit import style  # noqa: E402

import numpy as np  # noqa: E402

RESULTS = []


def rec(name, status, detail):
    RESULTS.append(dict(check=name, status=status, detail=detail))


def pdf_info(path):
    raw = open(path, "rb").read()
    # inflate compressed streams too, so object dictionaries inside object streams are visible
    blobs = [raw]
    for m in re.finditer(rb"stream\r?\n", raw):
        start = m.end()
        end = raw.find(b"endstream", start)
        try:
            blobs.append(zlib.decompress(raw[start:end]))
        except Exception:
            pass
    text = b"\n".join(blobs)
    mb = re.search(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]", raw)
    width = float(mb.group(3)) - float(mb.group(1)) if mb else None
    height = float(mb.group(4)) - float(mb.group(2)) if mb else None
    return dict(width=width, height=height, size=len(raw),
                type3=len(re.findall(rb"/Subtype\s*/Type3", text)),
                fonts=sorted(set(m.decode("latin1") for m in re.findall(rb"/BaseFont\s*/([^\s/>\]]+)", text))),
                embedded=len(re.findall(rb"/FontFile[23]?", text)),
                images=len(re.findall(rb"/Subtype\s*/Image", text)))


def srgb_to_lab(rgb):
    rgb = np.asarray(rgb, float)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


CVD = {  # Machado et al. 2009, severity 1.0, applied in linear RGB
    "deuteranopia": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                              [-0.011820, 0.042940, 0.968881]]),
    "protanopia": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                            [-0.003882, -0.048116, 1.051998]]),
}


def simulate(rgb, m):
    rgb = np.asarray(rgb, float)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    out = np.clip(lin @ m.T, 0, 1)
    return np.where(out <= 0.0031308, out * 12.92, 1.055 * out ** (1 / 2.4) - 0.055)


def hex_rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def overlap(a, b, tol=0.5):
    return (min(a[2], b[2]) - max(a[0], b[0]) > tol) and (min(a[3], b[3]) - max(a[1], b[1]) > tol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--venue", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-score", action="store_true", help="skip the aesthetic score")
    a = ap.parse_args()
    lay = json.load(open(a.stem + ".layout.json", encoding="utf-8"))
    venue = a.venue or lay["venue"]
    target = style.VENUE_WIDTHS.get(venue, lay["width_in"]) * 72

    # 1. PDF: width, fonts, raster images, size
    if os.path.exists(a.stem + ".pdf"):
        info = pdf_info(a.stem + ".pdf")
        if info["width"]:
            dev = abs(info["width"] - target) / target
            rec("width", "PASS" if dev <= 0.02 else "FAIL",
                f"{info['width']:.1f} pt vs {target:.1f} pt for {venue} ({dev:.1%})")
        rec("no_type3_fonts", "PASS" if info["type3"] == 0 else "FAIL", f"Type3 fonts: {info['type3']}; fonts: {info['fonts']}")
        rec("fonts_embedded", "PASS" if info["embedded"] >= 1 or not info["fonts"] else "FAIL",
            f"{info['embedded']} embedded font files")
        rec("vector_only", "PASS" if info["images"] == 0 else "WARN", f"{info['images']} raster images in PDF")
        rec("pdf_size", "PASS" if info["size"] < 1_000_000 else "WARN", f"{info['size'] / 1024:.0f} KB")
    else:
        rec("pdf_exists", "FAIL", "missing " + a.stem + ".pdf")

    # 2. PNG: dpi and pixel width
    try:
        from PIL import Image
        im = Image.open(a.stem + ".png")
        dpi = im.info.get("dpi", (0, 0))[0]
        exp_px = round(lay["width_in"] * 300)
        ok = abs(dpi - 300) < 1 and abs(im.size[0] - exp_px) <= 3
        rec("png_300dpi", "PASS" if ok else "FAIL", f"dpi={dpi:.0f}, width={im.size[0]} px (expected {exp_px})")
        g = np.asarray(im.convert("L"), float) / 255
        rec("not_blank", "PASS" if g.std() > 0.02 else "FAIL", f"pixel std {g.std():.3f}")
    except Exception as e:  # pragma: no cover
        rec("png", "FAIL", str(e))

    # 3. typography
    sizes = [t["size"] for t in lay["texts"] if t["role"] != "symbol"]
    if sizes:
        mn = min(sizes)
        rec("min_font_size", "PASS" if mn >= 6 else ("WARN" if mn >= 5 else "FAIL"),
            f"smallest text {mn:.1f} pt (>= 6 pt recommended at print size)")
        mx = max(sizes)
        rec("max_font_size", "PASS" if mx <= 10 else "WARN", f"largest text {mx:.1f} pt (body text is ~9-10 pt)")

    # 4. overlaps: text vs text, text vs block faces
    texts = lay["texts"]
    bad = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if overlap(texts[i]["bbox"], texts[j]["bbox"]):
                bad.append(f"'{texts[i]['s'][:18]}' x '{texts[j]['s'][:18]}'")
    for t in texts:
        if t["role"] in ("symbol", "inside", "title", "caption"):
            continue
        for b in lay["blocks"]:
            if str(b["tag"]).startswith("face:"):
                continue
            if overlap(t["bbox"], b["bbox"], tol=1.0):
                bad.append(f"'{t['s'][:18]}' on {b['tag']}")
    for t in texts:
        if t["role"] in ("symbol", "edge_label", "inside"):
            continue
        x0, y0, x1, y1 = t["bbox"]
        for arr in lay.get("arrows", []):
            if any(x0 + 1 < px < x1 - 1 and y0 + 1 < py < y1 - 1 for px, py in arr):
                bad.append(f"arrow crosses '{t['s'][:18]}'")
                break
    # isometric icons hiding each other (or hiding the arrow heads that point at them)
    icons = [b for b in lay["blocks"] if str(b["tag"]).startswith("icon:")]
    occl = []
    for i in range(len(icons)):
        for j in range(i + 1, len(icons)):
            p, q = icons[i]["bbox"], icons[j]["bbox"]
            ix = min(p[2], q[2]) - max(p[0], q[0]); iy = min(p[3], q[3]) - max(p[1], q[1])
            if ix > 0 and iy > 0:
                small = min((p[2] - p[0]) * (p[3] - p[1]), (q[2] - q[0]) * (q[3] - q[1]))
                if ix * iy > 0.15 * small:
                    occl.append(f"{icons[i]['tag'][5:]} / {icons[j]['tag'][5:]}")
    hidden = 0
    for arr in lay.get("arrows", []):
        tip = arr[-1]
        if sum(1 for b in icons if b["bbox"][0] < tip[0] < b["bbox"][2] and b["bbox"][1] < tip[1] < b["bbox"][3]) > 1:
            hidden += 1
    if icons:
        rec("no_occlusion", "PASS" if not occl and not hidden else "FAIL",
            ("icons overlap: " + ", ".join(occl[:5]) if occl else "") +
            (f"; {hidden} arrow heads under more than one icon" if hidden else "") or "icons do not hide each other")
    # labels written inside boxes must fit inside a box
    blocks_bb = [b["bbox"] for b in lay["blocks"]]
    for t in texts:
        if t["role"] != "inside":
            continue
        x0, y0, x1, y1 = t["bbox"]
        if not any(b[0] - 1 <= x0 and x1 <= b[2] + 1 and b[1] - 1 <= y0 and y1 <= b[3] + 1 for b in blocks_bb):
            bad.append(f"'{t['s'][:18]}' overflows its box (widen the box or add a line break)")
    rec("no_overlaps", "PASS" if not bad else "FAIL", "; ".join(bad[:8]) or "no text collisions")
    # arrows running through a block that is neither their source nor their target
    through = []
    solid = [b for b in lay["blocks"] if not str(b["tag"]).startswith(("face:", "icon:"))
             and (b["bbox"][2] - b["bbox"][0]) > 6 and (b["bbox"][3] - b["bbox"][1]) > 6]
    for arr in lay.get("arrows", []):
        if len(arr) < 2:
            continue
        s0, s1 = arr[0], arr[-1]
        for b in solid:
            x0, y0, x1, y1 = b["bbox"]
            ins = lambda p, m=0: x0 - m <= p[0] <= x1 + m and y0 - m <= p[1] <= y1 + m  # noqa: E731
            if ins(s0, 2) or ins(s1, 2) or any(ins(p, 2) for p in arr[-60:]):   # own source/target (or its head)
                continue
            if sum(1 for p in arr if x0 + 2 < p[0] < x1 - 2 and y0 + 2 < p[1] < y1 - 2) >= 3:
                through.append(str(b["tag"])[6:] if str(b["tag"]).startswith("block:") else str(b["tag"]))
    # solid blocks sitting on each other (wrong pos); oblique depth makes neighbours touch, so need > 25 % overlap
    stack = []
    for i in range(len(solid)):
        for j in range(i + 1, len(solid)):
            if solid[i]["tag"] == solid[j]["tag"]:        # parts of one composite shape (camera ring, slices)
                continue
            p, q = solid[i]["bbox"], solid[j]["bbox"]
            ix, iy = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
            if ix > 0 and iy > 0:
                small = min((p[2] - p[0]) * (p[3] - p[1]), (q[2] - q[0]) * (q[3] - q[1]))
                if ix * iy > 0.25 * small:
                    stack.append(f"{solid[i]['tag'][6:]} / {solid[j]['tag'][6:]}")
    rec("blocks_apart", "PASS" if not stack else "WARN",
        ("blocks overlap: " + ", ".join(stack[:6]) + " (fix pos / layout gap)") if stack else "no block sits on another")
    rec("arrows_clear", "PASS" if not through else "WARN",
        ("arrows pass through: " + ", ".join(sorted(set(through))[:6]) + " (change elbow / anchors / route)") if through
        else "no arrow runs through an unrelated block")

    # 5. outside canvas
    W, H = lay["width_in"] * 72, lay["height_in"] * 72
    clipped = [t["s"][:18] for t in texts if t["bbox"][0] < -0.5 or t["bbox"][1] < -0.5 or t["bbox"][2] > W + 0.5 or t["bbox"][3] > H + 0.5]
    rec("no_clipping", "PASS" if not clipped else "FAIL", ", ".join(clipped) or "all text inside the page")

    # 6. colours: count, face contrast, colour-blind separability
    kinds = lay.get("kinds", {})
    cols = [c for k, c in kinds.items() if k not in ("device", "neutral", "input")]
    rec("color_count", "PASS" if len(cols) <= 6 else "WARN", f"{len(cols)} module colours (<= 6 recommended)")
    low = []
    for k, c in kinds.items():
        L_front = srgb_to_lab(hex_rgb(style.shade(c, 1.0)))[0]
        L_side = srgb_to_lab(hex_rgb(style.shade(c, style.LIGHT_SIDE)))[0]
        if abs(L_front - L_side) < 10:
            low.append(f"{k} dL*={abs(L_front - L_side):.1f}")
    rec("face_contrast", "PASS" if not low else "WARN", ", ".join(low) or "front/side faces differ by >= 10 L*")
    worst = []
    names = list(kinds)
    for cvd, m in CVD.items():
        labs = {k: srgb_to_lab(simulate(hex_rgb(kinds[k]), m)) for k in names}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                d = float(np.linalg.norm(labs[names[i]] - labs[names[j]]))
                if d < 10:
                    worst.append(f"{cvd}: {names[i]}~{names[j]} dE={d:.1f}")
    rec("colorblind_safe", "PASS" if not worst else "WARN",
        "; ".join(worst[:6]) or "all module colours separable under deuteranopia/protanopia (dE >= 10)")

    # greyscale print: module colours should differ in lightness, not only in hue
    grey = []
    Ls = {k: float(srgb_to_lab(hex_rgb(c))[0]) for k, c in kinds.items() if k not in ("device",)}
    ks = list(Ls)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            if abs(Ls[ks[i]] - Ls[ks[j]]) < 7.5:
                grey.append(f"{ks[i]}~{ks[j]} dL*={abs(Ls[ks[i]] - Ls[ks[j]]):.1f}")
    rec("greyscale", "PASS" if not grey else "WARN",
        ("; ".join(grey[:6]) + " (fine if labels distinguish them; set \"palette\": \"print\" for greyscale printing)") if grey else "module colours differ in lightness (dL* >= 7.5)")

    fails = [r for r in RESULTS if r["status"] == "FAIL"]
    sc = None
    if not a.no_score and os.path.exists(a.stem + ".png"):
        from figkit import aesthetics
        sc = aesthetics.score(lay, a.stem + ".png", warn_count=sum(r["status"] == "WARN" for r in RESULTS))
    if a.json:
        out = dict(checks=RESULTS)
        if sc:
            out["aesthetic"] = dict(score=sc["score"], items=[dict(criterion=n, penalty=p, detail=m, fix=f)
                                                              for n, p, m, f in sc["items"]])
        print(json.dumps(out, indent=1, ensure_ascii=False))
    else:
        for r in RESULTS:
            print(f"[{r['status']:4}] {r['check']:<16} {r['detail']}")
        if sc:
            print(f"AESTHETIC SCORE: {sc['score']}/100  (soft; >= 85 good, 70-84 polish, < 70 rework - see references/aesthetic_rubric.md)")
            for n, p, m, f in sorted(sc["items"], key=lambda t: -t[1]):
                print(f"  {'-' + str(p) if p else ' ok':>4} {n:<16} {m}" + (f"\n{'':22}fix: {f}" if f else ""))
        print("RESULT:", "FAIL" if fails else "PASS")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
