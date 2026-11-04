"""Palette, shading and typography defaults for paper figures."""
from matplotlib.colors import to_rgb, to_hex

# Final print widths in inches (design the figure at this size, never rescale later).
VENUE_WIDTHS = {
    "cvpr-col": 3.25, "cvpr-full": 6.875,      # CVPR / ICCV / ECCV author kit
    "ieee-col": 3.5, "ieee-full": 7.16,        # IEEE two-column journals / conferences
    "neurips": 5.5, "iclr": 5.5, "icml-col": 3.25, "icml-full": 6.75,
    "word": 6.27,                              # A4 Word page with ~1 in margins
    "slide": 10.0,
}

# Module-kind fill colours: Paul Tol "light" scheme (colour-blind safe), mid-light so shading reads.
KIND_COLORS = {
    "input": "#DDDDDD",
    "stem": "#EEDD88",
    "backbone": "#EE8866",
    "neck": "#77AADD",
    "head": "#44BB99",
    "fusion": "#BBCC33",
    "output": "#99DDFF",
    "ours": "#FFAABB",
    "lane": "#44BB99",
    "object": "#EE8866",
    "depth": "#77AADD",
    "device": "#5A606B",
    "neutral": "#BBBBBB",
}
# "print": still colour-blind safe, and the main kinds also differ by >= 8 L* so they survive greyscale printing.
PALETTES = {
    "light": dict(KIND_COLORS),
    "print": dict(KIND_COLORS, input="#BBBBBB", stem="#EEDD88", backbone="#CC6677", neck="#77AADD",
                  head="#117733", output="#332288", fusion="#DDCC77", lane="#117733", object="#CC6677",
                  depth="#77AADD"),
}


def set_palette(name="light"):
    """Switch the module colours for this render ('light' pastel default, 'print' greyscale-safe)."""
    KIND_COLORS.clear()
    KIND_COLORS.update(PALETTES[name])


# Dark scheme for edges, arrows and text accents (Tol "dark"/high-contrast).
INK = "#222222"
EDGE_COLORS = {
    "main": "#444444",
    "lateral": "#004488",
    "skip": "#777777",
    "highlight": "#BB5566",
    "accent": "#D55E00",       # Okabe-Ito vermillion: reserve for "ours" / warnings
    "data": "#AA3377",
}
PLATFORM_COLORS = ["#E3EEF8", "#E6F2E0", "#FBE7DC", "#EFE6F5", "#F3F0DC"]
PANEL = {"color": "#8A94A6", "band": "#F2D3B6", "fill": None}
SOFT_SHADOW = True      # ambient-occlusion style contact shadow under blocks and slabs

_BASE = dict(kinds=dict(KIND_COLORS), edges=dict(EDGE_COLORS), platforms=list(PLATFORM_COLORS), panel=dict(PANEL))
THEMES = {
    # default: Paul Tol light fills, dark grey ink (CVPR / NeurIPS look)
    "cvpr-pastel": {},
    # warm orange / cream / blue like CLRNet, LaneATT
    "warm": dict(kinds=dict(input="#E7E6E6", stem="#FFE699", backbone="#F4B183", neck="#9DC3E6", head="#A9D18E",
                            fusion="#FFD966", output="#BDD7EE", ours="#FF8F8F", lane="#A9D18E", object="#F4B183",
                            depth="#9DC3E6", neutral="#D0CECE"),
                 edges=dict(main="#404040", lateral="#2E75B6", skip="#7F7F7F", highlight="#C55A11", accent="#C00000",
                            data="#7030A0"),
                 platforms=["#FBE5D6", "#DEEBF7", "#E2F0D9", "#FFF2CC", "#EDEDED"],
                 panel=dict(color="#E5A800", band="#F8CBAD", fill=None)),
    # single-hue blue technical look (BEV / transformer papers)
    "blueprint": dict(kinds=dict(input="#E7EEF7", stem="#CFE0F3", backbone="#A9C6E8", neck="#7FA7D9", head="#5B8BCB",
                                 fusion="#B9CCE4", output="#DDE8F5", ours="#F2A93B", lane="#5B8BCB", object="#A9C6E8",
                                 depth="#B9A7DA", neutral="#C9D3DF"),
                      edges=dict(main="#2F4F7F", lateral="#1F5FAF", skip="#7D8FA9", highlight="#F28E2B",
                                 accent="#E15759", data="#4E79A7"),
                      platforms=["#EAF1FA", "#E1EAF6", "#D8E4F3", "#EEF3F9", "#E5ECF5"],
                      panel=dict(color="#5B7DB1", band="#DCE6F2", fill=None)),
    # greyscale-safe (also colour-blind safe)
    "print": dict(kinds=dict(PALETTES["print"])),
}


def set_theme(name=None, palette=None):
    """Apply a theme (colours of kinds, edges, platforms, panels). Unknown/None -> default theme.
    'palette' is the older switch ('light'/'print') and is applied on top when given."""
    t = THEMES.get(name or "cvpr-pastel", {})
    KIND_COLORS.clear(); KIND_COLORS.update(_BASE["kinds"]); KIND_COLORS.update(t.get("kinds", {}))
    EDGE_COLORS.clear(); EDGE_COLORS.update(_BASE["edges"]); EDGE_COLORS.update(t.get("edges", {}))
    PLATFORM_COLORS[:] = t.get("platforms", _BASE["platforms"])
    PANEL.clear(); PANEL.update(_BASE["panel"]); PANEL.update(t.get("panel", {}))
    if palette and palette != "light":
        KIND_COLORS.update(PALETTES[palette])


def soft_shadow(cv, quad, z=0.04, spread=0.06, steps=3, alpha=0.05):
    """Contact shadow: a few slightly enlarged, faint copies of a footprint polygon (no blur filters)."""
    if not SOFT_SHADOW:
        return
    cx = sum(p[0] for p in quad) / len(quad)
    cy = sum(p[1] for p in quad) / len(quad)
    for k in range(steps, 0, -1):
        f = 1 + spread * k
        pts = [(cx + (px - cx) * f + 0.03 * k, cy + (py - cy) * f - 0.05 * k) for px, py in quad]
        cv.poly(pts, "#000000", None, 0, z, alpha)

LIGHT_TOP, LIGHT_FRONT, LIGHT_SIDE = 1.35, 1.0, 0.75   # oblique cuboids (light from top-left)
ISO_TOP, ISO_RIGHT, ISO_LEFT = 1.0, 0.86, 0.72         # isometric boxes (+x face, +y face)
EDGE_DARKEN = 0.45
LINE_W = 0.5            # pt, outlines
ARROW_W = 0.8           # pt, arrows
PANEL_W = 0.8           # pt, panel frames
EMPH_W = 1.2            # pt, emphasised paths (proposed module, warnings)
FONT_SIZE = 7.0         # pt at final print size (CVPR callouts 9 pt max, never below 6)
FONT_SMALL = 6.0

SANS = ["Helvetica", "Arial", "Liberation Sans", "Nimbus Sans", "TeX Gyre Heros", "FreeSans", "DejaVu Sans"]
SERIF = ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "TeX Gyre Termes",
         "STIX Two Text", "FreeSerif", "DejaVu Serif"]


def color(c):
    """Resolve a kind name, edge name or literal colour to hex."""
    if c in KIND_COLORS:
        return KIND_COLORS[c]
    if c in EDGE_COLORS:
        return EDGE_COLORS[c]
    return to_hex(c)


def shade(c, f):
    """f > 1 lightens toward white, f < 1 darkens toward black."""
    r, g, b = to_rgb(color(c))
    if f >= 1:
        out = tuple(v + (1 - v) * (f - 1) for v in (r, g, b))
    else:
        out = tuple(v * f for v in (r, g, b))
    return to_hex(tuple(min(1, max(0, v)) for v in out))


def legible(c, min_ratio=4.5):
    """Darken a colour until text in it reaches `min_ratio` WCAG contrast on white (arrow-coloured labels)."""
    def lum(rgb):
        lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    col = color(c)
    f = 1.0
    while f > 0.2 and 1.05 / (lum(to_rgb(shade(col, f))) + 0.05) < min_ratio:
        f -= 0.05
    return shade(col, f) if f < 1.0 else col


def pick_font(family="sans"):
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    for name in (SERIF if family == "serif" else SANS):
        if name in have:
            return name
    return "DejaVu Serif" if family == "serif" else "DejaVu Sans"


def apply_rc(family="sans"):
    import matplotlib as mpl
    font = pick_font(family)
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,   # TrueType, never Type 3
        "svg.fonttype": "none",                  # keep text editable in SVG
        "font.family": font, "font.size": FONT_SIZE,
        "mathtext.fontset": "stix" if family == "serif" else "dejavusans",
        "text.usetex": False,
        "savefig.dpi": 300,
    })
    return font


def default_family(venue):
    """IEEE venues typeset in Times, so default to serif there; sans elsewhere (CVPR/NeurIPS figures, Word, slides)."""
    return "serif" if str(venue).startswith("ieee") else "sans"
