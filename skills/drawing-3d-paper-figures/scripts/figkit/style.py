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

LIGHT_TOP, LIGHT_FRONT, LIGHT_SIDE = 1.35, 1.0, 0.75   # oblique cuboids (light from top-left)
ISO_TOP, ISO_RIGHT, ISO_LEFT = 1.0, 0.86, 0.72         # isometric boxes (+x face, +y face)
EDGE_DARKEN = 0.45
LINE_W = 0.5            # pt, outlines
ARROW_W = 0.8           # pt, arrows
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
