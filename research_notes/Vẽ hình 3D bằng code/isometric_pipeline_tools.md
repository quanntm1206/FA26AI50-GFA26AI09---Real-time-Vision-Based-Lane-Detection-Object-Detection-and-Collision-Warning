# Code-only isometric / 2.5D system-pipeline figures for papers (camera -> parallel workers -> fusion -> warning)

Scope: drawing isometric pipeline figures for ADAS/ML papers purely by code (no AI image generation), with vector output.
Research date: 2026-11-04. Network note: most doc sites (tikz.dev, wikipedia, blender.org, mingrammer.com, CTAN mirrors) were blocked for direct fetch in this session. Many findings below therefore rest on search-result extracts of those pages, not full-page reads. Items marked **[tested locally]** were run in this session on Linux (Python 3.13, drawsvg 2.4.2, cairosvg 2.9.1, matplotlib 3.11.2). The TikZ example was **not** compiled, because no TeX installation was available.

## Q1. Which code tools can produce isometric / 2.5D diagrams, and which are 2D-only?

### Takeaway
For publication figures, two routes work best. Use (a) **Python + a 10-line isometric projection function + drawsvg (or svgwrite/cairo)** for full control with SVG/PDF/PNG output, or (b) **TikZ with custom x/y/z unit vectors (or the `perspective` library's `isometric view`) plus the `3d` library's `canvas is … plane`** for a LaTeX-native PDF. Blender (orthographic camera + Freestyle SVG) and three.js (SVGRenderer) can give real 3D geometry, but they add friction. D2, Mermaid, Graphviz and mingrammer `diagrams` are essentially 2D layout engines.

### Cited Findings
**TikZ / PGF**
- The TikZ `perspective` library provides an `isometric view` style. It is shorthand for `3d view={-45}{35.26}` (azimuth −45°, elevation 35.26° = arctan(1/√2)). The manual notes that in isometric projection the angle between any pair of axes is 120°. Its example draws axes with `\draw[->] (-1,0,0) -- (1,0,0)` inside `\begin{tikzpicture}[isometric view]`. The same library offers a `tpp cs:x=..,y=..,z=..` coordinate system for perspective. — [TikZ manual: perspective library](https://www.tikz.dev/library-perspective); [pgfmanual source (CTAN mirror)](https://mirrors.huaweicloud.com/CTAN/graphics/pgf/base/doc/pgfmanual-en-library-perspective.tex)
- You can also set projected unit vectors directly with `x={(...)}, y={(...)}, z={(...)}` in the tikzpicture options. One answer notes that the `y` override must come before `z`. — [texwelt.de Q&A](https://www.texwelt.de/fragen/25241/tikz-3d-koordinatenachen-fur-raumpyramide-tetraeder-festlegen)
- The TikZ `3d` library (manual chapter) supplies the canvas-plane options used to draw flat things (arrows, text, circles) on xy/xz/yz planes. — [TikZ manual: 3d library](https://tikz.dev/library-3d)
- `tikz-3dplot`: `\tdplotsetmaincoords{θ}{φ}` takes two angles, a rotation about x and then about z, used with the `tdplot_main_coords` style (e.g. `\tdplotsetmaincoords{60}{110}`). The `.sty` header carries 2010 dates. — [tikz-3dplot.sty on CTAN](https://tug.ctan.org/graphics/pgf/contrib/tikz-3dplot/tikz-3dplot.sty); [tikz-3dplot documentation](https://ctan.net/graphics/pgf/contrib/tikz-3dplot/tikz-3dplot_documentation.pdf)

**Python**
- `drawsvg` (2.x, current 2.4.2 on PyPI) is a Python 3 library for generating SVG images and animations. It exports SVG, PNG and HTML. PNG export needs the Cairo system library, which pip does not install. Hyphenated SVG attributes map to underscores (`fill_opacity=0.5` → `fill-opacity`). The 1.x→2.x migration renamed `drawSvg`→`drawsvg` and `saveSvg`→`save_svg`. — [drawsvg 2.4.2 on PyPI](https://pypi.org/project/drawsvg/2.4.2/); [drawsvg on PyPI](https://pypi.org/project/drawsvg)
- **[tested locally]** matplotlib 3.11 supports `ax.set_proj_type("ortho")` plus `ax.view_init(elev=35.264, azim=-45)` on a 3D axis. With `bar3d` boxes it exports vector SVG. A 2D `matplotlib.transforms.Affine2D([[cos30,-cos30,0],[sin30,sin30,0],[0,0,1]])` maps the unit square onto the isometric rhombus, so you can use it for a "floor plane" of 2D patches. (Own test, no external source.)

**Blender (bpy)**
- Freestyle SVG Exporter add-on: you enable it under Preferences → Add-ons → Render, and its UI appears in the Render tab. Rendering with Freestyle writes an SVG next to the normal render, at the Output path. Fills take the object's material colour but are flagged "somewhat unstable". Freestyle styles per point while SVG styles per path, so some results can't be reproduced exactly. — [Blender 4.1 manual: Freestyle SVG Exporter](https://docs.blender.org/manual/en/4.1/addons/render/render_freestyle_svg.html)
- One basic workflow uses an orthographic camera, Freestyle lines, then the Freestyle SVG exporter with an output path. — [Blender Artists thread](https://blenderartists.org/t/how-to-export-svg/1111145/2)
- For an isometric camera, rotate it ~60° on X and 45° on Z, then switch to orthographic. True isometric uses X = 90° − 35.264° = 54.736°; 60° is the common "game" 2:1-ish variant. — [GameFromScratch: isometric tiles in Blender](https://gamefromscratch.com/creating-isometric-tiles-in-blender/)
- Known bug: Grease Pencil SVG/PDF export didn't export line art with an orthographic camera. The ticket is marked resolved, so check your version. — [Blender bug T86942](https://developer.blender.org/T86942)

**JavaScript**
- three.js `SVGRenderer` is an addon that must be imported from `three/addons/renderers/SVGRenderer.js`. It has no shadow support. — [three.js docs: SVGRenderer](https://threejs.org/docs/pages/SVGRenderer.html). An older gist shows an orthographic-camera isometric scene rendered to SVG (r68-era API). — [nitaku gist](https://gist.github.com/nitaku/3df4da046b56958e45cc). `OrthographicCamera` needs `updateProjectionMatrix()` after frustum changes. — [three.js docs: OrthographicCamera](https://threejs.org/docs/pages/OrthographicCamera.html)
- Isomer (jdan/isomer): an MIT-licensed isometric graphics library for HTML5 canvas with prisms and pyramids. It also accepts node-canvas, so it can run server-side from the command line. Its output is raster canvas, not SVG. — [jdan/isomer on GitHub](https://github.com/jdan/isomer); [isomer on npm](https://www.npmjs.com/package/isomer)
- Isoflow: a React isometric-diagram library, MIT, with a free MIT networking icon set. Its README says "NOT production ready". FossFLOW forks build on it, and the forks list different licences (Unlicense vs MIT). AlternativeTo lists Isoflow as freemium/proprietary, which likely refers to the hosted isoflow.io. `@isoflow/isopacks` provides AWS/Azure/GCP/Kubernetes isometric icon packs, licence unstated in the listing. — [TimKieu/isoflow](https://github.com/TimKieu/isoflow); [akx/FossFLOW](https://github.com/akx/FossFLOW); [yu8833/fossflow](https://github.com/yu8833/fossflow); [AlternativeTo: Isoflow](https://alternativeto.net/software/isoflow/about); [openapps.pro: isoflow](https://openapps.pro/apps/isoflow)

**Diagrams-as-code (mostly 2D)**
- D2 compiles to SVG. Its only "3D" is a `3d: true` style, which applies only to rectangles and squares (a pseudo-extrusion), plus `multiple` for a stacked effect. A separate third-party project, d2-blocks, renders D2 in 3D with three.js and shows one label line in 3D. — [D2 reference (skills.cat)](https://skills.cat/skills/itsjool/d2-mcp/d2); [Kalter666/d2-blocks](https://github.com/Kalter666/d2-blocks)
- Mermaid `architecture-beta` can use Iconify icon packs (`pack:icon`, e.g. `logos:aws-lambda`) after `mermaid.registerIconPacks`, since Mermaid v11.1.0. A `?` icon appears when the pack isn't registered. — [EventCatalog Mermaid docs](https://www.eventcatalog.dev/docs/development/components/diagram-syntax/mermaid.md); [harmalh/aws-mermaid-icons](https://github.com/harmalh/aws-mermaid-icons)
- mingrammer `diagrams`: v0.25.1 (Nov 22 2025), MIT, Python ≥3.9. It uses Graphviz to render and ships built-in AWS/Azure/GCP node sets. — [diagrams on PyPI](https://pypi.org/project/diagrams/)

### Inferences
- **Comparison for this use case (camera/phone → Lane/Object/Depth workers → fusion → warning/UI):**

| Tool | True isometric | Vector out | Control of labels/arrows | Reproducible Win+Linux | Effort | Verdict |
|---|---|---|---|---|---|---|
| Python + drawsvg/svgwrite + own `iso()` | yes (exact) | SVG; PDF/PNG via cairosvg | full | yes (Cairo DLL needed on Windows for PNG/PDF) | low–med | **Best default** |
| TikZ (x/y/z vectors or `isometric view`) + `3d` lib | yes | PDF (native), SVG via dvisvgm/pdftocairo | full, LaTeX fonts match paper | yes (TeX Live/MiKTeX) | med | **Best for LaTeX papers** |
| matplotlib mplot3d ortho | yes | SVG/PDF | weak (z-order bugs between objects, axes clutter) | yes | low | OK for simple box stacks |
| Blender bpy + ortho cam + Freestyle SVG | yes (real 3D, real occlusion) | SVG (lines plus unstable fills), PNG | text is hard; add labels afterwards in SVG/TikZ | yes, but heavy install | high | Use for hero/teaser figures with real meshes |
| three.js SVGRenderer | yes | SVG (no shadows) | medium | needs browser or headless | med–high | Niche |
| Isoflow / FossFLOW | yes (GUI + JSON model) | PNG mainly (SVG not confirmed) | GUI-driven | yes (web) | low | Not "code-only"; licence varies by fork |
| D2 / Mermaid / Graphviz / mingrammer diagrams | no (2D; D2 `3d:` is a box-extrusion trick) | SVG/PDF | auto-layout | yes | lowest | Good for a 2D twin of the figure, not isometric |

- Graphviz-based tools (mingrammer `diagrams`, Graphviz itself) do 2D auto-layout only. You could feed node coordinates from Graphviz into the isometric projector (layout in 2D, then project the plane), which gives "auto-layout + isometric" cheaply. This is my own idea, not seen in a source.
- Painter's algorithm is enough for pipeline figures. Draw objects in order of increasing (x + y) and then z, and draw only the 3 visible faces per box. Blender or three.js is needed only when objects interpenetrate.

### Gaps
- I could not fetch the full TikZ manual pages to quote the exact PGF version that introduced the `perspective` library.
- I could not confirm whether the Freestyle SVG exporter is still bundled or moved to extensions.blender.org in Blender 4.2+. The blender.org extensions site was unreachable, and search returned only 4.0/4.1 manual pages.
- I could not confirm FossFLOW's current export formats (PNG/SVG/JSON), because the GitHub fetch failed (404 / access not enabled).
- I found no maintained Python library dedicated to isometric *vector* diagrams. Everyone rolls their own projection (no reliable source either way).

## Q2. Isometric math: projection matrix, dimetric alternatives, extruded boxes, stacked planes, shadows, arrows

### Takeaway
Use `X = (x − y)·cos30°`, `Y = (x + y)·sin30° − z` (screen y down). That is "isometric drawing" (true lengths). True isometric *projection* additionally scales by √(2/3) ≈ 0.816, which only changes overall size. Build every element (box faces, platforms, arrows, circles, text) from 3D points and project, so arrows and circles lie correctly on planes.

### Cited Findings
- Isometric transform = rotation about the vertical axis by β = 45°, then about the horizontal axis by α = arcsin(tan 30°) ≈ 35.264°, followed by orthographic projection onto the screen plane. That gives `R_x(α)·R_y(β)`, and α = arcsin(1/√3) = arctan(1/√2). — [Wikipedia: Isometric projection](https://en.wikipedia.org/wiki/Isometric_projection)
- A camera-rotation formulation lists (−45°, 35.264°, 30°) intrinsic XYZ or (−35.264°, 45°, 0°) extrinsic XYZ, with matrix entries 1/√2, 1/√3, 1/√6. Its sign conventions differ from Wikipedia's, so check before reuse. — [scrapbox: Isometric Projection](https://scrapbox.io/0b5vr/Isometric_Projection)
- TikZ's isometric view uses azimuth −45°, elevation 35.26°, and projected axes 120° apart. — [TikZ manual: perspective](https://www.tikz.dev/library-perspective)
- Blender "game isometric" uses 60° on X and 45° on Z with an orthographic camera. — [GameFromScratch](https://gamefromscratch.com/creating-isometric-tiles-in-blender/)

### Inferences
- **Closed forms (derived from the rotations above):**
  - Isometric drawing (what most figures use): `X = (x − y)·√3/2`, `Y_svg = (x + y)/2 − z`. In TikZ (y up): `x={(0.866cm,-0.5cm)}, y={(-0.866cm,-0.5cm)}, z={(0,1cm)}`.
  - True isometric projection: multiply by √(2/3) ≈ 0.8165. This is irrelevant for figures, which get rescaled anyway.
  - **2:1 "pixel/game" dimetric:** axes at arctan(1/2) ≈ 26.565° instead of 30°, so `X = (x − y)`, `Y = (x + y)/2 − z·k`. It gives crisper pixel-aligned edges in PNG and a slightly flatter look.
  - **Dimetric 7°/42° (engineering) or "military/planometric" (floor at 45°, z vertical):** planometric keeps the floor plan undistorted, which is handy when the floor is itself a 2D layout from Graphviz.
- **Extruded box:** for a box at (x, y, z) with size (w, l, h), draw three faces in this order: the +y face (darkest, ~72% brightness), the +x face (~86%), then the top (100%). These are the only visible faces for this view direction. **[tested locally]** in the Python example below.
- **Stacked "platform" layers (typical ML system figures):** thin slabs `box(..., h=0.2–0.3)`. Lay them out along +x for a left-to-right pipeline, or stack them in z with a gap (z = 0, 1.5, 3) for layered architectures (sensor → model → application). Draw lower and back layers first. Vertical connectors between stacked layers are straight screen-vertical lines, because z projects to the screen's vertical.
- **Shadows:** cheapest is the slab footprint offset by (+0.3, +0.3) in world x/y on the ground plane, black at 10–15% opacity. **[tested locally]** CairoSVG ignored `feGaussianBlur` in the PDF (it stayed a crisp translucent polygon with an SMask and no raster image). So treat the blur as optional decoration, and prefer plain translucent polygons when strict vector output matters.
- **Arrows on the isometric plane:** build the arrow outline (shaft and head) as a 2D polygon in world (x, y) at height z, then project each vertex. The head then foreshortens correctly. A plain SVG `marker-end` or TikZ arrow tip stays screen-aligned, which looks "stuck on". **[tested locally]**
- **Circles (wheels, lenses, GPU fans):** sample 32 points of a circle in the relevant world plane and project them. This gives the exact ellipse with no ellipse-axis math. **[tested locally]**

### Gaps
- I found no authoritative style guide (e.g. from CVPR/NeurIPS author kits) that prescribes isometric versus dimetric angles for figures. The choice is aesthetic.

## Q3. Icon sources (licences OK for papers) and procedural icons

### Takeaway
For papers, the safest path is to **draw simple device icons procedurally from boxes and cylinders** (phone = tall thin box + screen quad; GPU = PCB slab + fin boxes; server = 3 stacked slabs; car = body + cabin + projected-circle wheels). Under 15 lines each, licence-free, and stylistically consistent. When you need ready-made art, Kenney packs (CC0) and the Isoflow networking set (MIT) are isometric. Tabler (MIT) and Lucide (ISC) are 2D icons you can place as front-facing labels or shear onto a face.

### Cited Findings
- Kenney isometric packs (Isometric Assets, Miniature Bases/Farm, Isometric Blocks, Miniature Library/Dungeon) are listed as CC0 1.0. Commercial use is allowed and attribution is not required ("appreciated"). The Isometric Landscape page defers to the licence file inside the zip. Most Kenney isometric packs are **raster** sprites, not vector. — [Kenney Isometric Assets (itch.io)](https://kenney.itch.io/kenney-isometric-assets); [Isometric Miniature Bases](https://kenney-assets.itch.io/isometric-miniature-bases); [Isometric Blocks (OpenGameArt)](https://opengameart.org/content/isometric-blocks); [Isometric Landscape (kenney.nl)](https://www.kenney.nl/assets/isometric-landscape)
- Isoflow's free networking isometric icon set is MIT, and its React library is MIT. Isopacks (AWS/Azure/GCP/K8s) have no licence stated in the listing, so check before use. Cloud-vendor icon terms apply to AWS/Azure/GCP art. — [TimKieu/isoflow](https://github.com/TimKieu/isoflow); [openapps.pro: isoflow](https://openapps.pro/apps/isoflow)
- Tabler Icons: MIT, ~5k–6k icons on a 24×24 grid with 2px stroke. Lucide: ISC, with Feather-derived icons under MIT, so keep both notices. Counts vary by snapshot date. — [Tabler icons (GitHub mirror)](https://github.com/nordeio/tabler-icons); [Tabler vs Lucide comparison](https://www.allsvgicons.com/compare/tabler-vs-lucide/); [DEV: Lucide vs Tabler vs Phosphor](https://dev.to/svgicons/lucide-vs-tabler-vs-phosphor-which-free-icon-set-fits-your-ui-4ocl)
- Mermaid can pull 200k+ Iconify icons (licences vary per pack). — [EventCatalog Mermaid docs](https://www.eventcatalog.dev/docs/development/components/diagram-syntax/mermaid.md)

### Inferences
- **Putting a 2D SVG icon (Tabler/Lucide) onto an isometric face:** wrap the icon's `<g>` in `transform="matrix(a b c d e f)"`. The columns are the projected world axes of that face. Top face (x-y plane): `matrix(cos30 sin30 −cos30 sin30 X0 Y0)`. +x side face (y-z plane): `matrix(−cos30 sin30 0 1 X0 Y0)`, with icon-down mapping to world −z. +y face (x-z plane): `matrix(cos30 sin30 0 1 X0 Y0)`. The Python example's `plane_label` uses exactly this for text. **[tested locally for the top face]**
- For papers, credit icon packs in the acknowledgements even when CC0. Keep MIT/ISC notices in the figure source repo.
- Avoid vendor logos (NVIDIA, Apple, car brands) inside figures unless the licence allows it. Procedural generic shapes sidestep trademark questions.

### Gaps
- I found no maintained open **vector** isometric set of automotive/ADAS devices (car, dashcam, phone, edge GPU) with a clear licence. Procedural drawing is the practical answer.

## Q4. Keeping text readable on isometric figures

### Takeaway
Keep **all functional labels screen-aligned (front-facing)** with a white halo or translucent white box, placed above or beside the object. Shear text onto a plane only for short "decal" annotations (e.g. "frames @30 fps" on a platform), and never for anything the reader must read quickly.

### Cited Findings
- In TikZ, nodes are not transformed by coordinate or canvas transforms unless `transform shape` is given. So nodes placed at 3D coordinates stay front-facing by default, and `canvas is xy plane at z=…` plus `transform shape` shears them onto the plane. — [TikZ manual: 3d library](https://tikz.dev/library-3d)
- D2's 3D extension also limits labels (one line per label in 3D), which shows the general difficulty of text in 3D views. — [Kalter666/d2-blocks](https://github.com/Kalter666/d2-blocks)

### Inferences
- **[tested locally]** CairoSVG ignores the SVG `paint-order="stroke"` attribute. A white stroke halo then covers the glyph fill and the text disappears in the PNG/PDF. Browsers honour it. The robust fix is to emit each label twice (white stroked copy, then filled copy), as in the example below.
- Rules of thumb:
  1. Use ≥ 7 pt at final print size (the PNG/PDF should be exported at final column width: 3.3 in for one column, 6.9 in for a full CVPR/IEEE width).
  2. Use the paper's sans font (or TikZ inheriting the document font).
  3. Use a leader line from label to object if it can't sit directly above.
  4. Keep stage titles in a top row at equal screen height, not following the isometric diagonal, so they read as a header.
  5. Don't put labels on the darker side faces.

### Gaps
- I found no empirical study on readability of sheared versus flat labels in technical figures. This is an established convention, not measured evidence.

## Q5. Output: SVG/PDF vector + 300 dpi PNG; embedding in LaTeX and Word

### Takeaway
Generate SVG as the master. Convert it to **PDF for LaTeX** (`\includegraphics`, no shell-escape needed) and **SVG or 300-dpi PNG for Word**. In TikZ, the PDF is native. Set PNG DPI metadata explicitly, because converters don't.

### Cited Findings
- Word, PowerPoint, Outlook and Excel for Microsoft 365 on Windows, Mac, Android and Windows Mobile support inserting and editing SVG (Insert → Pictures → This Device). iOS can edit but not insert. "Convert to Shape" disassembles an SVG on Windows. — [Microsoft Support: Edit SVG images in Microsoft 365](https://support.microsoft.com/en-us/topic/69f29d39-194a-4072-8c35-dbe5e7ea528c)
- A May 2026 thread reports Word failing to save documents with SVGs inserted via "Link to File". The moderator advised embedding instead. Word 2016 may not list .svg, and Word 2019 shows it under "All Pictures". — [Microsoft Q&A](https://learn.microsoft.com/en-us/answers/a/12776517); [Microsoft Q&A (older)](https://learn.microsoft.com/en-us/answers/a/10976196)
- LaTeX `svg` package: `\includesvg` calls Inkscape to export the SVG and lets LaTeX render the text. It requires `--shell-escape` and an Inkscape CLI (`inkscape -V`). `\includeinkscape` includes pre-exported files without shell-escape. — [svg package manual (CTAN)](https://tex.org.uk/graphics/svg/doc/svg.pdf); [Baeldung: SVG in LaTeX](https://www.baeldung.com/cs/latex-svg-images)
- drawsvg PNG export needs the Cairo system library, which pip doesn't install. — [drawsvg on PyPI](https://pypi.org/project/drawsvg/2.4.2/)

### Inferences
- **[tested locally]** `cairosvg.svg2pdf(...)` produced a pure-vector PDF (0 raster images). `cairosvg.svg2png(..., scale=300/96)` on a 720×435 px drawing gave 2250×1359 px (7.5 in wide at 300 dpi). But the PNG had **no pHYs/DPI metadata**, so fix it with Pillow: `Image.open(p).save(p, dpi=(300, 300))`. Better still, size the drawing at final width: 3.3 in × 96 = 317 px for one column, then `scale = 300/96`.
- Recommended pipeline:
  - Python: `figure.svg` → `cairosvg` → `figure.pdf` (LaTeX) and `figure.png` (Word / slides, 300–600 dpi).
  - TikZ: `pdflatex` standalone → `figure.pdf`; `pdftocairo -png -r 300 -singlefile figure.pdf figure` (poppler) or `magick -density 300`; SVG via `dvisvgm --pdf figure.pdf` or `pdftocairo -svg`.
  - On Windows, the Cairo DLL for cairosvg comes most easily from the GTK runtime or conda (`conda install cairo`). Otherwise skip cairosvg and convert with `inkscape figure.svg --export-type=pdf,png --export-dpi=300` (Inkscape 1.x CLI), which also emits EMF for older Word versions. These CLI flags are from prior knowledge and were not re-verified in this session.
- To get fonts matching the paper in a Python-made figure, either convert text to paths or embed via PDF (cairosvg embeds the system font). Alternatively, export without text and add labels in LaTeX by overlaying with `\begin{overpic}` or a TikZ node layer.

### Gaps
- I could not verify the current Windows install story for cairosvg (Cairo DLL) from an official page.
- The Inkscape CLI flags were not re-verified this session.

## Q6. Minimal example code: isometric 3-stage pipeline with arrows and labels

### Takeaway
The Python/drawsvg script below is **[tested locally]**. It renders three platform slabs (Sensing / Parallel inference / Fusion & warning) and procedural phone, GPU×3, server and car icons. It also draws foreshortened plane arrows (including converging fan-in to fusion), flat labels with halos and a sheared plane decal, and exports SVG + PDF + ~300 dpi PNG. The TikZ variant implements the same idea but was **not compiled** (no TeX in this session).

### Cited Findings
- APIs used: `drawsvg.Drawing / Lines / Text / Ellipse / Filter / Raw / save_svg`. — [drawsvg on PyPI](https://pypi.org/project/drawsvg/2.4.2/)
- TikZ: `x/y/z` vector options — [texwelt.de](https://www.texwelt.de/fragen/25241/tikz-3d-koordinatenachen-fur-raumpyramide-tetraeder-festlegen); `canvas is xy plane at z=…`, `canvas is xz plane at y=…` — [TikZ 3d library](https://tikz.dev/library-3d); alternative `isometric view` — [TikZ perspective library](https://www.tikz.dev/library-perspective)

### Inferences

**Python (drawsvg + cairosvg).** `pip install drawsvg cairosvg`. Run it to get `iso_pipeline.svg/.pdf/.png`. A tested copy is at `/tmp/claude-0/-home-user-FA26AI71-vision-adas/057c0886-a636-56ea-8ad5-bc729e8f57db/scratchpad/iso_pipeline.py`. That is session scratch space; the code below is the canonical copy.

```python
"""Isometric 3-stage ADAS pipeline figure, pure code -> SVG / PDF / PNG.
deps: pip install drawsvg cairosvg   (cairosvg needs the Cairo C lib)"""
import math
import drawsvg as dw

# World: x -> right-down, y -> left-down, z -> up.  SVG y axis points down.
C, S = math.cos(math.radians(30)), math.sin(math.radians(30))
U = 40.0                    # px per world unit
OX, OY = 200, 115           # screen position of world origin

def iso(x, y, z=0.0):       # 30-deg isometric drawing (no 0.816 foreshortening)
    return (OX + (x - y) * C * U, OY + (x + y) * S * U - z * U)

def pts(*xyz):
    out = []
    for p in xyz: out += iso(*p)
    return out

def shade(hex_color, f):    # f<1 darken, f>1 lighten
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    cl = lambda v: max(0, min(255, int(v * f if f <= 1 else v + (255 - v) * (f - 1))))
    return f"#{cl(r):02x}{cl(g):02x}{cl(b):02x}"

STROKE = dict(stroke="#33363d", stroke_width=0.8, stroke_linejoin="round")

def box(d, x, y, z, w, l, h, color):          # 3 visible faces only
    top   = pts((x, y, z+h), (x+w, y, z+h), (x+w, y+l, z+h), (x, y+l, z+h))
    right = pts((x+w, y, z), (x+w, y+l, z), (x+w, y+l, z+h), (x+w, y, z+h))
    left  = pts((x, y+l, z), (x+w, y+l, z), (x+w, y+l, z+h), (x, y+l, z+h))
    d.append(dw.Lines(*left,  close=True, fill=shade(color, 0.72), **STROKE))
    d.append(dw.Lines(*right, close=True, fill=shade(color, 0.86), **STROKE))
    d.append(dw.Lines(*top,   close=True, fill=color, **STROKE))

def shadow(d, x, y, z, w, l, off=0.35):       # footprint offset on ground plane
    p = pts((x+off, y+off, z), (x+w+off, y+off, z), (x+w+off, y+l+off, z), (x+off, y+l+off, z))
    d.append(dw.Lines(*p, close=True, fill="#000", fill_opacity=0.12, filter=blur))

def flat_label(d, text, x, y, z, size=13, weight="normal", color="#1d1f24"):
    sx, sy = iso(x, y, z)                      # screen-aligned => always readable
    kw = dict(text_anchor="middle", dominant_baseline="middle",
              font_family="Helvetica, Arial, sans-serif", font_weight=weight)
    # halo as a separate copy: CairoSVG ignores paint-order="stroke"
    d.append(dw.Text(text, size, sx, sy, fill="white", stroke="white", stroke_width=3,
                     stroke_linejoin="round", **kw))
    d.append(dw.Text(text, size, sx, sy, fill=color, **kw))

def plane_label(d, text, x, y, z, size=12, color="#1d1f24"):
    """Text sheared onto the top plane: text +x -> world +x, text +y(down) -> world +y."""
    sx, sy = iso(x, y, z)
    d.append(dw.Text(text, size, 0, 0, text_anchor="middle", dominant_baseline="middle",
                     font_family="Helvetica, Arial, sans-serif", fill=color,
                     transform=f"matrix({C} {S} {-C} {S} {sx} {sy})"))

def arrow_on_plane(d, p0, p1, z, color="#d1495b"):
    """Arrow polygon built in world x-y then projected -> head foreshortens correctly."""
    (x0, y0), (x1, y1) = p0, p1
    L = math.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / L, (y1 - y0) / L; nx, ny = -uy, ux
    sw, hw, hl = 0.09, 0.25, 0.45
    bx, by = x1 - ux * hl, y1 - uy * hl
    poly = [(x0+nx*sw, y0+ny*sw), (bx+nx*sw, by+ny*sw), (bx+nx*hw, by+ny*hw), (x1, y1),
            (bx-nx*hw, by-ny*hw), (bx-nx*sw, by-ny*sw), (x0-nx*sw, y0-ny*sw)]
    d.append(dw.Lines(*pts(*[(px, py, z) for px, py in poly]), close=True, fill=color))

def circle_xz(d, cx, y, cz, r, n=32, **kw):   # circle in vertical x-z plane -> exact ellipse
    p = [(cx + r*math.cos(t), y, cz + r*math.sin(t)) for t in (2*math.pi*k/n for k in range(n))]
    d.append(dw.Lines(*pts(*p), close=True, **kw))

# ---- procedural device icons ----
def phone(d, x, y, z):
    box(d, x, y, z, 0.15, 0.8, 1.5, "#3a3f4b")
    scr = pts((x+.151, y+.08, z+.1), (x+.151, y+.72, z+.1), (x+.151, y+.72, z+1.4), (x+.151, y+.08, z+1.4))
    d.append(dw.Lines(*scr, close=True, fill="#7fc8f8"))

def gpu(d, x, y, z, color):
    box(d, x, y, z, 1.4, 0.9, 0.25, "#2b2f36")                       # PCB
    for i in range(5):                                                # heat-sink fins
        box(d, x + 0.15 + i*0.24, y + 0.1, z + 0.25, 0.08, 0.7, 0.3, color)

def car(d, x, y, z, color="#2e86ab"):
    box(d, x, y, z+0.15, 1.6, 0.85, 0.35, color)                     # body
    box(d, x+0.35, y+0.05, z+0.5, 0.85, 0.75, 0.3, shade(color, 1.35))  # cabin
    for wx in (0.35, 1.25):                                           # wheels on visible +y face
        circle_xz(d, x+wx, y+0.86, z+0.2, 0.2, fill="#222", stroke="#000", stroke_width=0.6)
        circle_xz(d, x+wx, y+0.87, z+0.2, 0.08, fill="#bbb")

def server(d, x, y, z):
    for k in range(3): box(d, x, y, z + k*0.32, 0.9, 0.9, 0.28, "#9aa5b1")

# ---- scene (painter's order: platforms -> plane arrows -> devices -> labels) ----
W, H = 720, 435
d = dw.Drawing(W, H, origin=(0, 0))
blur = dw.Filter(x="-20%", y="-20%", width="140%", height="140%")
blur.append(dw.Raw('<feGaussianBlur stdDeviation="2.5"/>'))
d.append(dw.Rectangle(0, 0, W, H, fill="white"))

stages = [(0.0, "#dbe9f6", "Sensing"), (4.2, "#e4f1dc", "Parallel inference"),
          (8.4, "#fbe3d6", "Fusion & warning")]
PW, PL, PH = 3.2, 4.0, 0.25
for x0, col, _ in stages:
    shadow(d, x0, 0, 0, PW, PL); box(d, x0, 0, 0, PW, PL, PH, col)
top = PH

for i in range(3):   # camera frames -> 3 parallel workers
    arrow_on_plane(d, (3.0, 0.8 + i*1.25), (5.0, 0.8 + i*1.25), top + 0.001)
for i in range(3):   # workers -> fusion (fan-in)
    arrow_on_plane(d, (6.6, 0.8 + i*1.25), (8.7, 0.85), top + 0.001, color="#555")
arrow_on_plane(d, (9.3, 1.45), (9.6, 2.2), top + 0.001, color="#555")   # fusion -> car/HMI

phone(d, 1.2, 1.6, top)
for i, c in enumerate(("#76b041", "#f4a259", "#5b8e7d")):              # Lane / Object / Depth
    gpu(d, 5.1, 0.35 + i*1.25, top, c)
server(d, 8.8, 0.4, top)
car(d, 9.1, 2.3, top)

for x0, _, title in stages:
    flat_label(d, title, x0 + PW/2, -0.6, top + 2.2, size=15, weight="bold")
for i, name in enumerate(("Lane", "Object", "Depth")):
    flat_label(d, name, 5.0, 0.8 + i*1.25, top + 0.9, size=11)
flat_label(d, "Phone camera", 1.3, 2.0, top + 1.95, size=11)
flat_label(d, "Fusion", 9.25, 0.85, top + 1.45, size=11)
flat_label(d, "FCW / LDW alert", 11.4, 2.2, top + 0.9, size=11, color="#c0392b")
plane_label(d, "frames @30 fps", 1.6, 3.5, top, size=10, color="#4a5560")

d.save_svg("iso_pipeline.svg")
try:
    import cairosvg
    cairosvg.svg2pdf(url="iso_pipeline.svg", write_to="iso_pipeline.pdf")              # vector PDF for LaTeX
    cairosvg.svg2png(url="iso_pipeline.svg", write_to="iso_pipeline.png", scale=300/96)  # ~300 dpi
    from PIL import Image                                                               # stamp DPI metadata
    Image.open("iso_pipeline.png").save("iso_pipeline.png", dpi=(300, 300))
except Exception as e:
    print("PNG/PDF skipped:", e)
```

Bugs found and fixed while testing (useful pitfalls):
1. The plane-text matrix had the y-column sign flipped, which mirrored the text. The correct matrix for the top plane is `matrix(C S −C S X Y)`.
2. Arrows drawn after the devices overlapped them. Draw plane arrows before the objects that stand on the plane.
3. Wheels drawn before the body were hidden. Draw features on a visible face after that face.
4. `paint-order` halos break in CairoSVG.
5. The `⚠` glyph was missing from the fallback font (rendered as a tofu box). Avoid emoji/symbol glyphs, or draw the warning triangle as a polygon.

**TikZ variant (untested: not compiled in this session).** It uses the same world convention, `pdflatex fig.tex`.

```latex
\documentclass[tikz,border=4pt]{standalone}
\usetikzlibrary{3d,arrows.meta}
\definecolor{sense}{HTML}{DBE9F6}\definecolor{infer}{HTML}{E4F1DC}\definecolor{fuse}{HTML}{FBE3D6}
\definecolor{lane}{HTML}{76B041}\definecolor{obj}{HTML}{F4A259}\definecolor{dep}{HTML}{5B8E7D}
\definecolor{pcb}{HTML}{2B2F36}\definecolor{srv}{HTML}{9AA5B1}\definecolor{carc}{HTML}{2E86AB}
\tikzset{
  iso/.style={x={(0.866cm,-0.5cm)}, y={(-0.866cm,-0.5cm)}, z={(0cm,1cm)}}, % 30-deg isometric
  % alternative: \usetikzlibrary{perspective} and [isometric view]  (= 3d view={-45}{35.26});
  % check its axis orientation, it differs from the vectors above.
  edge/.style={draw=black!75, line width=0.4pt, line join=round},
  lbl/.style={font=\sffamily\small, fill=white, fill opacity=0.85, text opacity=1,
              inner sep=1pt, rounded corners=1pt},
}
% \isobox{x}{y}{z}{w}{l}{h}{colour}: +y face, +x face, top (painter's order)
\newcommand{\isobox}[7]{%
  \filldraw[edge, fill=#7!72!black] (#1,{#2+#5},#3) -- ++(#4,0,0) -- ++(0,0,#6) -- ++(-#4,0,0) -- cycle;
  \filldraw[edge, fill=#7!86!black] ({#1+#4},#2,#3) -- ++(0,#5,0) -- ++(0,0,#6) -- ++(0,-#5,0) -- cycle;
  \filldraw[edge, fill=#7] (#1,#2,{#3+#6}) -- ++(#4,0,0) -- ++(0,#5,0) -- ++(-#4,0,0) -- cycle;}
\begin{document}
\begin{tikzpicture}[iso]
  % platforms with flat translucent shadows
  \foreach \x/\c in {0/sense, 4.2/infer, 8.4/fuse}{
    \fill[black, opacity=0.12] ({\x+0.35},0.35,0) -- ++(3.2,0,0) -- ++(0,4,0) -- ++(-3.2,0,0) -- cycle;
    \isobox{\x}{0}{0}{3.2}{4}{0.25}{\c}}
  % arrows + decal lying on the platform top plane (z = 0.25)
  \begin{scope}[canvas is xy plane at z=0.25]
    \foreach \i in {0,1,2}
      \draw[-{Triangle[length=4mm,width=4mm]}, line width=2.2pt, red!70!black]
        (3.0,{0.8+1.25*\i}) -- (5.0,{0.8+1.25*\i});
    \foreach \i in {0,1,2}
      \draw[-{Triangle[length=4mm,width=4mm]}, line width=2.2pt, black!65]
        (6.6,{0.8+1.25*\i}) -- (8.7,0.85);
    \draw[-{Triangle[length=3mm,width=3mm]}, line width=2.2pt, black!65] (9.3,1.45) -- (9.6,2.2);
    \node[transform shape, font=\sffamily\scriptsize, text=black!65] at (1.6,3.5) {frames @30\,fps};
  \end{scope}
  % devices
  \isobox{1.2}{1.6}{0.25}{0.15}{0.8}{1.5}{pcb}                                   % phone
  \fill[cyan!40] (1.351,1.68,0.35) -- (1.351,2.32,0.35) -- (1.351,2.32,1.65) -- (1.351,1.68,1.65) -- cycle;
  \foreach \i/\c in {0/lane,1/obj,2/dep}{                                          % 3 GPU workers
    \isobox{5.1}{0.35+1.25*\i}{0.25}{1.4}{0.9}{0.25}{pcb}
    \foreach \k in {0,...,4}
      \isobox{5.25+0.24*\k}{0.45+1.25*\i}{0.5}{0.08}{0.7}{0.3}{\c}}
  \foreach \k in {0,1,2} \isobox{8.8}{0.4}{0.25+0.32*\k}{0.9}{0.9}{0.28}{srv}     % fusion server
  \isobox{9.1}{2.3}{0.4}{1.6}{0.85}{0.35}{carc}                                    % car body
  \isobox{9.45}{2.35}{0.75}{0.85}{0.75}{0.3}{carc!60!white}                         % cabin
  \begin{scope}[canvas is xz plane at y=3.16]                                      % wheels on +y face
    \foreach \w in {9.45,10.35}{\fill[black!85] (\w,0.45) circle (0.2); \fill[black!30] (\w,0.45) circle (0.08);}
  \end{scope}
  % flat (front-facing) labels: nodes ignore the canvas transform unless 'transform shape'
  \foreach \x/\t in {1.6/Sensing, 5.8/Parallel inference, 10.0/Fusion \& warning}
    \node[font=\sffamily\bfseries] at (\x,-0.6,2.45) {\t};
  \foreach \i/\t in {0/Lane,1/Object,2/Depth} \node[lbl] at (5.0,{0.8+1.25*\i},1.15) {\t};
  \node[lbl] at (1.3,2.0,2.2) {Phone camera};
  \node[lbl] at (9.25,0.85,1.7) {Fusion};
  \node[lbl, text=red!70!black] at (11.4,2.2,1.15) {FCW / LDW alert};
\end{tikzpicture}
\end{document}
```
- TikZ caveats (my inference, unverified):
  - Inside `canvas is … plane`, line *width* is not foreshortened. Whether arrow tips follow the canvas transform should be checked visually. If they look screen-aligned, replace them with a filled polygon arrow as in the Python version.
  - `\foreach` with colour names in `#7!72!black` relies on xcolor expanding `\c`. This normally works, but test it.
  - Convert to PNG with `pdftocairo -png -r 300 -singlefile fig.pdf fig`, and to SVG with `dvisvgm --pdf fig.pdf`.

**Blender (optional, for teaser-quality real 3D) — outline only, not tested:**
- Camera: `cam.data.type = 'ORTHO'`, `cam.rotation_euler = (radians(54.736), 0, radians(45))`.
- Freestyle: `scene.render.use_freestyle = True`, with the Freestyle SVG Exporter add-on enabled for SVG lines.
- Render headless: `blender -b scene.blend -P build.py -f 1`.
- Add text labels afterwards in SVG/TikZ, not in Blender.

### Gaps
- The TikZ example has not been compiled, so it could have small syntax issues (especially the `\foreach` + `\isobox` argument expansion and the `canvas is xz plane` wheel placement).
- The Blender outline is not tested. The add-on's packaging in Blender 4.2+ is unverified (see Q1 gaps).
- I did not survey specific CVPR/NeurIPS isometric teaser figures, because the source sites were not reachable. I can't cite which papers used which tool.
