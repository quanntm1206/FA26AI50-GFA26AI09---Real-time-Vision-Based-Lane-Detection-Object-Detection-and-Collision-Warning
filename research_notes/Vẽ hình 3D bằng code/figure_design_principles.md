# Design principles for professional architecture / pipeline figures in CV/ML papers (with emphasis on 3D / 2.5D figures drawn in code)

> Research-access note: this session's network blocked most primary hosts (journals.plos.org, ncbi.nlm.nih.gov / pmc, nature.com and research-figure-guide.nature.com, personal.sron.nl (Paul Tol), ibm.com, arxiv.org). Primary text was read directly only from GitHub-hosted sources: the official CVPR author kit, the ICLR template, the matplotlib default `matplotlibrc`, R's `grDevices` source (Okabe-Ito hex codes), Paul Tol's official `tol-colors` Python package (from PyPI), and PlotNeuralNet's TikZ code. Everything else comes from search-engine snippets and is marked as such. Statements about what specific papers' figures (ResNet, FPN, YOLO, DETR, BEVFormer, SAM, etc.) look like are my own recollection, not checked this session, so they are listed under Inferences only.

## Q1. Visual conventions in strong architecture figures (colour coding, palettes, tensor encoding, legends, flow, grouping, dashed paths)

### Takeaway
The sources agree on a few points. Colour must be used deliberately and must never be the only cue (CVPR asks for a second cue on top of colour). Use a small, colourblind-safe qualitative palette (Okabe-Ito, 8 colours; Paul Tol bright/vibrant, 7; muted, 10), with pale tints for large fills. Keep one visual vocabulary throughout: one arrow style, one colour per module type, and in 3D tensor figures, box dimensions proportional to tensor dimensions.

### Cited Findings
- CVPR author kit (official, `sec/2_formatting.tex`): "a significant subset of reviewers and readers may have a color vision deficiency; red-green blindness is the most frequent kind. Hence, avoid relying only on color as the discriminative feature in plots (such as red vs green lines), but add a second discriminative feature to ease disambiguation." — [CVPR author kit, 2_formatting.tex](https://github.com/cvpr-org/author-kit/blob/main/sec/2_formatting.tex)
- Okabe-Ito palette, exact hex as shipped in R `palette.colors()`: black `#000000`, orange `#E69F00`, sky blue `#56B4E9`, bluish green `#009E73`, yellow `#F0E442`, blue `#0072B2`, vermillion `#D55E00`, reddish purple `#CC79A7`, grey `#999999`. — [R source, grDevices/colorstuff.R](https://github.com/wch/r-source/blob/trunk/src/library/grDevices/R/colorstuff.R)
- Wong (Nature Methods 2011, "Points of View: Color blindness"): up to 8% of men and 0.5% of women of Northern European ancestry have red-green colour blindness. Wong suggests replacing red with magenta (and green with turquoise), and gives an 8-colour palette (the same colours as Okabe-Ito). A follow-up correspondence warns that blue on black is hard to see and that yellow overlapping blue can look nearly identical to yellow. — [Wong 2011 PDF mirror](https://nature.berkeley.edu/garbelottoat/wp-content/uploads/nmeth.1618.pdf-WT.pdf) (search snippet); [Nature Methods correspondence](https://www.nature.com/articles/nmeth.1737.pdf) (search snippet)
- Paul Tol qualitative sets (exact hex from the official `tol-colors` 2.2.0 package):
  - **bright** (7): `#4477AA` blue, `#EE6677` red, `#228833` green, `#CCBB44` yellow, `#66CCEE` cyan, `#AA3377` purple, `#BBBBBB` grey
  - **vibrant** (7): `#EE7733` orange, `#0077BB` blue, `#33BBEE` cyan, `#EE3377` magenta, `#CC3311` red, `#009988` teal, `#BBBBBB` grey
  - **muted** (9 + pale grey): `#CC6677` rose, `#332288` indigo, `#DDCC77` sand, `#117733` green, `#88CCEE` cyan, `#882255` wine, `#44AA99` teal, `#999933` olive, `#AA4499` purple, `#DDDDDD` pale grey
  - **high-contrast** (3 + b/w): `#004488` blue, `#DDAA33` yellow, `#BB5566` red (also survives greyscale printing)
  - **medium-contrast** (light/dark pairs): `#6699CC`/`#004488`, `#EECC66`/`#997700`, `#EE99AA`/`#994455`
  - **pale** (backgrounds, text cells): `#BBCCEE`, `#FFCCCC`, `#CCDDAA`, `#EEEEBB`, `#CCEEFF`, `#DDDDDD`
  - **light** (9): `#77AADD`, `#EE8866`, `#EEDD88`, `#FFAABB`, `#99DDFF`, `#44BB99`, `#BBCC33`, `#AAAA00`, `#DDDDDD`
  - **dark** (for text/outlines on pale fills): `#222255`, `#663333`, `#225522`, `#666633`, `#225555`, `#555555`
  - diverging/sequential maps (for heatmaps, attention, BEV occupancy): `sunset`, `BuRd`, `PRGn`, `YlOrBr`, `iridescent`, with a defined "bad" (NaN) colour for each. — [tol-colors on PyPI (colors.json)](https://pypi.org/project/tol-colors/)
- PlotNeuralNet (a widely used TikZ generator for 3D CNN block figures) colour-codes by **layer type**: Conv = light yellow-orange (`rgb:yellow,5;red,2.5;white,5`), Conv+ReLU = a slightly more saturated band of the same hue, Pool = dark red, Unpool = dark blue-green, FC = light blue-violet, Softmax = dark magenta, Sum = blue-green. Box **width encodes channel count, height/depth encode spatial size**, with `xlabel` = channels (e.g. 64) and `zlabel` = spatial size (e.g. 256). Default box `fill opacity=0.4`, hidden back edges `densely dashed, opacity=.7`, connection arrows `ultra thick, opacity=0.7`, skip ("copy") connections in their own dark blue-grey colour. — [PlotNeuralNet pycore/tikzeng.py](https://github.com/HarisIqbal88/PlotNeuralNet/blob/master/pycore/tikzeng.py); [layers/Box.sty](https://github.com/HarisIqbal88/PlotNeuralNet/blob/master/layers/Box.sty)
- NN-SVG (another standard generator) produces FCNN, LeNet-style and AlexNet-style 3D-block figures and exports SVG "suitable for inclusion in academic papers". — [NN-SVG README](https://cdn.jsdelivr.net/gh/alexlenail/nn-svg@master/README.md) (search snippet)
- Marshall, Freitas & Jay (PLOS ONE 2025, e0318800) is described as the first evidence-based framework for formatting neural-network system diagrams. It was built from interviews, card sorting and feedback, and a corpus study found that diagrams complying with the guidelines correlate with higher citation counts (correlation only). One guideline from the earlier interview study is to **use only one type of arrow**. The authors also found "high diversity of usage, perception and preference", i.e. there is no agreed standard style. — [PLOS ONE 2025](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0318800) (search snippet); [arXiv 2008.12566](https://arxiv.org/abs/2008.12566v3) (search snippet). A Reddit r/ML discussion likewise says "there is not really an agreed upon style" — [aitopics mirror](https://aitopics.org/doc/news:AD7C6530) (search snippet)
- Rougier et al. 2014, Rule 6 "Use color effectively" (quoting Tufte: colour can be an ally or an enemy), Rule 8 "Avoid chartjunk", Rule 9 "Message trumps beauty". — [Rougier et al. 2014, PLoS Comput Biol 10(9):e1003833](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4161295/) (search snippet; full text not reachable)

### Inferences
Checklist (derived from the above plus my familiarity with the named papers; not checked this session):
- **Colour count:** use 3–5 hues for module *types* (e.g. backbone / neck / head / loss / data) plus one neutral grey for tensors and plumbing. More than about 7 categorical hues exceeds every Tol and Okabe-Ito set. Hue means module *type*, never "this is block #3".
- **Saturation:** fill large areas with **pale/light** tints (Tol *pale*/*light*, or Okabe-Ito at 20–40% opacity on white). Use the **saturated/dark** member of the same hue for outlines, arrows and text on that module. Reserve one saturated accent (e.g. Tol vibrant orange `#EE7733` or Okabe-Ito vermillion `#D55E00`) for "our novel module", so the eye finds the contribution first. This matches what I recall of FPN, YOLOP, CLRNet and BEVFormer: one highlighted new block on an otherwise muted figure.
- **Second cue besides colour** (required by CVPR): use different shapes (box vs trapezoid vs circle for ⊕/⊗), text labels on every block, line style (solid = main path, dashed = optional / training-only / auxiliary loss / stop-gradient, dotted = inference-only or "repeated N×"), or hatching.
- **Avoid** red-vs-green pairs, rainbow/jet for anything sequential, and pure `#FF0000`/`#00FF00`/`#0000FF`.
- **3D tensor blocks:** keep sizes proportional (or log-proportional) to H×W×C. Draw height/depth for spatial size and width (thickness) for channels, which is the PlotNeuralNet convention. Label each block with its shape, either as `H/8 × W/8 × 256` or as stride notation (C3/C4/C5, P3–P5 as in FPN/YOLO necks). Use the same scale for all blocks in one figure. If the size range is huge (e.g. 1024² image vs 7×7 map), use a sub-linear (log or sqrt) scale and say so in the caption.
- **Flow:** go left→right for pipelines (input on the left, output on the right). Top→bottom is fine for single-column stacks (Transformer-encoder style). Avoid crossing arrows. Route skip connections *above* the main path (U-Net/ResNet style) in a distinct colour.
- **Grouping:** wrap stages (Backbone / Neck / Head, Encoder / Decoder) in rounded rectangles with very light fill (`#F5F5F5`–`#EEEEEE` or a Tol *pale* tint) and a thin grey or dashed outline. Put the stage title top-left inside the box. Use the nesting depth the architecture actually has, at most 2 levels.
- **Legend:** if you use more than 3 colours or line styles, add a compact legend row (bottom or top-right), or label every block directly. Direct labels are better than a legend when space allows. Never use a legend *and* unlabeled colour blocks for the same meaning.
- **One arrow style** for data flow (Marshall et al.). If a second semantic arrow is needed (gradient, loss supervision), make it differ in *both* colour and dash pattern, and say what it means in the legend.
- **Operators:** use small circles with ⊕ (add), ⊗/⊙ (multiply), © (concat), the same size everywhere (about 1.2–1.5× cap height).

### Gaps
- Could not read Marshall et al.'s Table 6 (full guideline list) or Paul Tol's technical note text (personal.sron.nl blocked), so Tol's own wording on when to use pale/light/dark is not quoted. The usage advice above is inferred from the set names.
- Did not inspect the actual figures of ResNet, FPN, YOLO, DETR, CLRNet, YOLOP, BEVFormer or SAM this session (arxiv.org blocked). Statements about their style are recollection.

## Q2. Lighting and shading rules for pseudo-3D (light direction, face brightness ratios, outlines, gradients, shadows)

### Takeaway
Use one consistent light source, usually from the top-left (or top-front). The top face is the lightest, the face toward the light is mid-tone, and the far side is the darkest. Use flat per-face fills rather than gradients, and thin, consistent outlines. Sources agree on the ordering but give no canonical numeric ratios; the ratios below are an engineering recommendation.

### Cited Findings
- With top-left light, "the top side should be the brightest". — [Kethsong isometric pixel-art tutorial](https://kethsong.blogspot.com/2017/07/isometric-pixel-art-tutorial-ii-shading.html) (search snippet)
- A design guide assigns lightest to the top, medium to the left and darkest to the right face. — [Boundev isometric illustration guide](https://www.boundev.ai/blog/isometric-illustration-tutorial-design-guide-2026) (search snippet)
- Other guides note the order depends on the light position: the side facing the light is brightest, the far side darkest. With a bottom-left light the top plane becomes dark, so "top lightest" only holds for top-lit scenes. — [Northlake isometric guide](https://students.northlake.wa.edu.au/StudentHTML/IsoPixArt/chapter3point2.html); [Creative Bloq](https://www.creativebloq.com/3d/create-isometric-grid-based-3d-lettering-7112725) (search snippets)
- IBM Design Language (isometric style): "Keep the direction, or source, of light consistent within your illustration or set of illustrations." — [IBM isometric style](https://www.ibm.com/design/language/illustration/isometric-style/design) (search snippet)
- PlotNeuralNet achieves its 3D look with flat fills at `fill opacity=0.4`, dashed hidden edges at opacity 0.7, and no gradients. — [Box.sty](https://github.com/HarisIqbal88/PlotNeuralNet/blob/master/layers/Box.sty)
- Rougier et al. Rule 8 "Avoid chartjunk" (decorative elements that don't carry the message). — [Rougier 2014](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4161295/) (search snippet)

### Inferences
Checklist (numbers are my recommendation, not from a source):
- **Light:** top-left-front, fixed for **all** figures in the paper.
- **Face tones from one base colour C (work in HSL/OKLCH lightness, keep hue constant):**
  - top face = C lightened by about +12–20 L* (or a mix of 25–35% white)
  - front face (facing the viewer/light) = C (base)
  - side face (away from the light) = C darkened by about −12–20 L* (or a mix of 15–25% black)
  - So the luminance ratio top : front : side is roughly 1.0 : 0.85 : 0.7. Keep the front-to-side difference ≥ 10 L* so the faces stay distinct in greyscale print, but ≤ 25 L* so pale palettes don't turn muddy.
- **Outlines:** draw a single stroke weight on every visible edge, 0.4–0.6 pt at final print size (within Nature's 0.25–1 pt range, see Q4). The stroke colour is the dark variant of the face hue or `#333333`–`#555555`, not pure black on pastel fills. Hidden edges, if shown, are dashed at 50–70% opacity (PlotNeuralNet). Use the same stroke weight for all blocks.
- **Stacked feature maps** (multi-channel slabs, FPN pyramids): offset copies by a constant (dx, dy) of about 3–6% of slab width and draw them back-to-front (painter's algorithm). Fade the back copies (opacity 0.4–0.7) rather than drawing shadows.
- **Projection:** use one projection for the whole figure: oblique/cabinet (depth axis at 30–45°, depth scaled ×0.5) or isometric (30°). Do not mix. For BEV / camera-frustum figures, perspective is fine, but put the vanishing points outside the figure so distortion stays mild.
- **Avoid:** drop shadows, glows, bevels, radial gradients, specular highlights, and textured fills. These add visual noise and rasterise badly. If depth needs reinforcing, a very light ground shadow (≤ 10% black, no blur) is the maximum.
- **Transparency:** if faces are semi-transparent, keep alpha ≥ 0.6 on front faces so overlapping blocks stay legible. Prefer pre-blended opaque colours, because transparency can rasterise or print inconsistently in some PDF viewers and printers (my experience; not sourced).

### Gaps
- Found no published numeric face-brightness ratio standard for scientific 3D figures. IBM's numeric shading guidance (if any) could not be read because ibm.com was blocked.

## Q3. Typography (font family, minimum size at print width, math labels, capitalisation)

### Takeaway
Size figure text to match the paper at the figure's **final** width: CVPR/ICCV body 10 pt Times, captions 9 pt, callouts 9 pt Helvetica. In practice, use 6–9 pt in-figure text (never below about 5–6 pt) in a font matching the body (Times / Computer Modern) or a clean sans (Helvetica/Arial). Set math in the same font as the paper's math.

### Cited Findings
- CVPR: main text "10-point Times"; "captions of the figures and tables should be in 9-point Roman type"; "**Callouts should be 9-point Helvetica, non-boldface type**"; "Wherever Times is specified, Times Roman may also be used." — [CVPR author kit 2_formatting.tex](https://github.com/cvpr-org/author-kit/blob/main/sec/2_formatting.tex)
- CVPR: "Resize fonts in figures to match the font in the body text, and choose line widths that render effectively in print. Readers (and reviewers), even of an electronic copy, may choose to print your paper … must not assume that they can zoom in to see tiny details on a graphic." "Please ensure that any point you wish to make is resolvable in a printed copy of the paper." — [CVPR author kit](https://github.com/cvpr-org/author-kit/blob/main/sec/2_formatting.tex)
- CVPR style loads `times` (`\RequirePackage{times}`). — [cvpr.sty](https://github.com/cvpr-org/author-kit/blob/main/cvpr.sty)
- ICLR 2026 template: `\textwidth 5.5 true in`, Times font. — [ICLR Master-Template iclr2026_conference.sty](https://github.com/ICLR/Master-Template/blob/master/iclr2026/iclr2026_conference.sty)
- Nature: all fonts in submitted figures between **5 pt and 7 pt** at final size. — [Nature final submission](https://www.nature.com/nature/for-authors/final-submission) (search snippet)
- IEEE Standards graphics guide suggests Times New Roman and Arial, with fonts embedded. — [IEEE stylegraph.pdf](https://mentor.ieee.org/myproject/file/Public/mytools/draft/stylegraph.pdf) (search snippet)
- matplotlib's default `font.size` is 10 pt, and tick/label sizes are defined relative to it. — [matplotlibrc](https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/mpl-data/matplotlibrc)

### Inferences
Checklist:
- **Design at final size.** Set the canvas to the exact print width (3.25 in single column / 6.875 in full width for CVPR/ICCV; 5.5 in for NeurIPS/ICLR, see Q4). Insert it with `\includegraphics[width=\linewidth]` at scale 1.0, so 1 pt in the code equals 1 pt on paper.
- **Size hierarchy at print size:** block labels 7–8 pt; stage/group titles 8–9 pt (bold or small caps); tensor-shape annotations 6–7 pt; never < 5 pt (Nature's floor). Aiming for ≥ 6 pt gives a safety margin. Use at most 3 sizes per figure.
- **Font family:** either (a) match the body (Times / `TeX Gyre Termes` / `STIX Two` for Times-based CVPR/ICLR/NeurIPS/ECCV, Computer Modern for default-LaTeX venues), or (b) use one sans (Helvetica/Arial/`TeX Gyre Heros`/Liberation Sans) for callouts as CVPR specifies. Use one family per figure and the same choice across all figures.
- **Math:** render symbols (`$F_{l}$`, `$\mathbf{Q}, \mathbf{K}, \mathbf{V}$`, `$H\times W\times C$`) with LaTeX (matplotlib `text.usetex=True` or `mathtext.fontset='stix'` / `'cm'`, TikZ natively). They must match the paper's equations exactly: same symbol, same bold/italic convention. Use `×` (U+00D7 / `\times`), not the letter "x".
- **Capitalisation:** pick one rule (Title Case for module names, sentence case for descriptions) and apply it everywhere. Module names should match the text exactly (e.g. "Deformable Attention" in the figure = in Sec. 3).
- **Weight:** regular weight for labels; bold only for stage titles or "Ours". No all-caps paragraphs; no rotated text except vertical axis labels.

### Gaps
- Could not read the NeurIPS style file (no reachable official repo). The 5.5 in text width is confirmed for ICLR only; NeurIPS is believed to be identical (ICLR derives from the NeurIPS style) but this was not verified this session. The ECCV (Springer LNCS, about 12.2 cm text width) template was not checked.

## Q4. Export (vector vs raster, dpi, font embedding, widths, file size)

### Takeaway
Export line-art and diagram figures as **vector PDF** with fonts embedded as TrueType (matplotlib `pdf.fonttype=42`) or as LaTeX/TikZ-native output. Rasterise only photo/feature-map insets at 300 dpi (photos) to 600 dpi (line art) at final size. Size the canvas to the venue's column width so no rescaling happens in LaTeX.

### Cited Findings
- CVPR/ICCV page geometry: text area 6⅞ in (17.46 cm) wide × 8⅞ in (22.54 cm); columns 3¼ in (8.25 cm) wide with a 5/16 in (0.8 cm) gap; "All printed material, including text, illustrations, and charts, must be kept within a print area 6⅞ × 8⅞ in". `cvpr.sty` sets `\textwidth 6.875in`. — [CVPR 2_formatting.tex](https://github.com/cvpr-org/author-kit/blob/main/sec/2_formatting.tex); [cvpr.sty](https://github.com/cvpr-org/author-kit/blob/main/cvpr.sty)
- CVPR: "it is almost always best to use `\includegraphics`, and to specify the figure width as a multiple of the line width", e.g. `width=0.8\linewidth`, `myfile.pdf`. The kit officially supports a 2-column teaser (`cuted`/`strip` environment). — [CVPR 2_formatting.tex](https://github.com/cvpr-org/author-kit/blob/main/sec/2_formatting.tex); [preamble.tex](https://github.com/cvpr-org/author-kit/blob/main/preamble.tex)
- ICLR text width 5.5 in (single column). — [ICLR 2026 sty](https://github.com/ICLR/Master-Template/blob/master/iclr2026/iclr2026_conference.sty)
- Nature: printed widths 89 mm (single) / 183 mm (double), max height 170 mm; line/stroke widths 0.25–1 pt. — [Nature final submission](https://www.nature.com/nature/for-authors/final-submission); [Nature research figure guide](https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/) (search snippets)
- IEEE: 600 dpi for line art and 300 dpi for photographs at final printed size; vector EPS best for line art. Some IEEE venues specify > 300 dpi colour/greyscale and > 600 dpi B/W line art. Fonts "shall be embedded". — [IEEE Author Center: Create original graphics](https://books.ieeeauthorcenter.ieee.org/prepare-your-book-manuscript/create-original-graphics/); [IEEE Network author guidelines](https://comsoc.org/publications/magazines/ieee-network/author-guidelines); [IEEE stylegraph.pdf](https://mentor.ieee.org/myproject/file/Public/mytools/draft/stylegraph.pdf) (search snippets; values differ slightly across IEEE documents)
- matplotlib defaults: `pdf.fonttype: 3` and `ps.fonttype: 3` ("Output Type 3 (Type3) or Type 42 (TrueType)"); `svg.fonttype: path` (glyphs as paths) vs `none` (keep as text); `pdf.compression: 6`; `savefig.dpi: figure`; `figure.dpi: 100`; `savefig.bbox: standard`. — [matplotlibrc](https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/mpl-data/matplotlibrc)
- Rougier et al. Rule 10 "Get the right tool" lists matplotlib, R, TikZ and Inkscape (vector-capable tools). — [Rougier 2014](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4161295/) (search snippet)

### Inferences
Checklist:
- Width targets (inches): CVPR/ICCV/WACV/IEEE-2col **3.25 (single) / 6.875 (full)**; NeurIPS/ICLR **5.5** (full); a half-width side-by-side figure in ICLR = about 2.7 in. Height ≤ about 40% of the page for a pipeline figure (≈ 3.5 in for CVPR full width) so it leaves room for text.
- matplotlib: `rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'font.family': 'serif', 'font.serif': ['Times New Roman','TeX Gyre Termes','STIX Two Text'], 'mathtext.fontset': 'stix'})`, then `fig.set_size_inches(6.875, h)`, `savefig('fig.pdf', bbox_inches='tight', pad_inches=0.01)`. Type 3 (the default) produces bitmap-ish or non-searchable glyphs that some publisher checkers (e.g. IEEE PDF eXpress) reject. The rejection point is from my experience, not a source above.
- TikZ/PGF (PlotNeuralNet style): compile `standalone` → PDF. Fonts come from the LaTeX run (Type 1), so they match the paper automatically. This is the most robust route for 3D block figures.
- SVG → PDF (drawsvg, svgwrite, D3): convert with Inkscape/cairosvg/rsvg-convert, and check that text stays text or is converted to outlines consistently (outlined text is safe but not searchable).
- Raster insets (input images, feature maps, attention maps): embed at 300 dpi at their final printed size (a 1-inch-wide inset needs about 300 px, not 1024 px). Use `rasterized=True` for dense scatter or heat layers inside an otherwise vector figure to keep file size down.
- File size: aim for < 1–2 MB per figure PDF. A pipeline figure that is pure vector should usually be < 300 KB. Larger sizes mean un-downsampled embedded photos or hundreds of thousands of path objects. This is a practical heuristic; arXiv/OpenReview limits were not verified.
- Colour mode: keep RGB/sRGB (conferences are digital-first). Do not hand-convert to CMYK.

### Gaps
- Exact arXiv / OpenReview total size limits and the CVPR camera-ready PDF checks (e.g. Type 3 font rejection) were not verified this session.

## Q5. Common critiques and mistakes (Rougier, Tufte, Nature/IEEE, CVPR)

### Takeaway
The recurring failures are: text too small at print size; colour as the only cue (and red/green); default styles left untouched; decoration (gradients, shadows, clip-art 3D) that carries no information; inconsistent symbols, arrows and naming; and figures that need zooming. Every source surveyed treats clarity of the message as more important than looks.

### Cited Findings
- Rougier et al. 2014, ten rules: (1) know your audience, (2) identify your message, (3) adapt the figure to the support medium, (4) captions are not optional, (5) do not trust the defaults, (6) use colour effectively, (7) do not mislead the reader, (8) avoid chartjunk, (9) message trumps beauty, (10) get the right tool. — [Rougier, Droettboom & Bourne 2014](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4161295/) (search snippet; supporting code at [rougier/ten-rules](https://github.com/rougier/ten-rules))
- CVPR: figures must be "resolvable in a printed copy"; don't assume readers can zoom; match figure fonts to body text; don't rely on colour alone. — [CVPR author kit](https://github.com/cvpr-org/author-kit/blob/main/sec/2_formatting.tex)
- CVPR: the teaser (Fig. 1) "typically [is] even more [important], as it's the first figure the reader will see"; figure captions go below figures; short captions are centred. — [CVPR author kit](https://github.com/cvpr-org/author-kit/blob/main/sec/2_formatting.tex)
- Marshall et al.: guideline-compliant NN diagrams correlate with higher citation counts; one arrow type; widely varying practice in the field. — [PLOS ONE 2025](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0318800); [arXiv 2008.12566](https://arxiv.org/abs/2008.12566v3) (search snippets)
- Wong 2011: red/green reliance excludes about 8% of male readers. — [Wong 2011](https://nature.berkeley.edu/garbelottoat/wp-content/uploads/nmeth.1618.pdf-WT.pdf) (search snippet)

### Inferences
Common mistakes checklist for code-generated architecture figures:
1. Figure designed at 12 in wide and shrunk to 3.25 in, so 10 pt labels become about 2.7 pt. **Fix:** design at final width.
2. Default matplotlib look (DejaVu Sans next to a Times paper, Type 3 fonts, `tab10` colours) left in place. This breaks Rougier rule 5.
3. Too many hues (> 6), or hue used for identity rather than type; rainbow fills.
4. Red/green, or colour-only distinction between train-only and inference paths.
5. Inconsistency: the same module drawn in two colours across figures; "FFN" in the figure vs "MLP" in the text; mixed arrowheads; mixed corner radii; mixed stroke widths.
6. 3D for its own sake: perspective blocks whose sizes don't match tensor shapes, gradients/drop shadows/glow, mixed projections, inconsistent light direction.
7. Arrows that cross, overlap block labels, or don't touch their target (gaps or overshoot). Arrowheads too big (> about 2× stroke-length ratio) or too small to see at print size.
8. Crowding: no whitespace between stages. Use a uniform gap of about 1–1.5× block height between stages and ≥ 2 mm padding inside group boxes.
9. Missing tensor shapes or symbols that the text refers to, or symbols that differ from the equations.
10. Caption that only names the figure. The caption should state the takeaway and define every colour or line style not in a legend (Rougier rule 4).
11. Huge PDFs from embedded full-resolution photos, or rasterised whole diagrams (blurry text, failed font checks).
12. Elements outside the 6⅞ in print area (CVPR) or a teaser taller than needed.

### Gaps
- Could not access Tufte's primary texts or specific reviewer-comment corpora. No source quantifying how often reviewers complain about figures was found.

## Q6. Verifying figure quality automatically

### Takeaway
Treat the figure as a build artifact with checks. Assert the canvas width equals the venue width, compute the minimum font size and minimum stroke at print scale, verify font embedding (`pdffonts`: no Type 3, all `emb=yes`), render at 100% and at greyscale or CVD-simulation, and run contrast checks on text against its fill.

### Cited Findings
- CVPR's own test is legibility on paper without zoom. — [CVPR author kit](https://github.com/cvpr-org/author-kit/blob/main/sec/2_formatting.tex)
- matplotlib exposes the relevant knobs: `pdf.fonttype` (3 vs 42), `svg.fonttype` (path vs none), `savefig.dpi`, `savefig.bbox`. — [matplotlibrc](https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/mpl-data/matplotlibrc)
- Nature limits: 5–7 pt fonts, 0.25–1 pt strokes; IEEE limits: 300/600 dpi. These can be used as numeric thresholds. — [Nature final submission](https://www.nature.com/nature/for-authors/final-submission) (search snippet); [IEEE Author Center](https://books.ieeeauthorcenter.ieee.org/prepare-your-book-manuscript/create-original-graphics/) (search snippet)
- Paul Tol and Okabe-Ito palettes are designed to stay distinguishable under colour-vision deficiency (Wong 2011: Okabe-Ito "can be differentiated by individuals with red-green color blindness"). — [Wong 2011](https://nature.berkeley.edu/garbelottoat/wp-content/uploads/nmeth.1618.pdf-WT.pdf) (search snippet)

### Inferences
Suggested automated pipeline (tools are standard; thresholds are my recommendations):
- **Size check:** read the PDF MediaBox (`pdfinfo fig.pdf` → `Page size: W x H pts`). Assert W ≈ 234 pt (3.25 in) or 495 pt (6.875 in) for CVPR, or 396 pt (5.5 in) for ICLR/NeurIPS, ±2%. If LaTeX will scale the figure, compute scale s = target_width / W.
- **Min font size:** in matplotlib, walk `fig.findobj(matplotlib.text.Text)` and assert `t.get_fontsize() * s ≥ 6` (hard fail < 5). For SVG, parse `font-size` × s. For any PDF, use `pdfplumber`/PyMuPDF `page.get_text('dict')` spans → `span['size'] * s`.
- **Min stroke:** walk `Line2D`/`Patch` line widths (or PyMuPDF `page.get_drawings()` → `width`) and assert ≥ 0.25 pt × (1/s). Recommended 0.4–1.0 pt.
- **Fonts:** `pdffonts fig.pdf` → fail on any `Type 3` row or `emb no`; check the family matches the paper (Times/Termes/STIX or Helvetica/Arial).
- **Raster resolution:** `pdfimages -list fig.pdf` gives x-ppi/y-ppi per embedded image. Assert ≥ 300 (photos) and flag > 600 (wasted size).
- **Visual proof:** `pdftoppm -r 150 -png fig.pdf` and view at 100% on screen (≈ print size). Also render at 72 dpi as a "zoomed-out reviewer" check, and convert to greyscale (`-gray`) to confirm the faces of 3D blocks and module types still differ.
- **CVD simulation:** use `colorspacious` (`cspace_convert(img, {'name':'sRGB1+CVD','cvd_type':'deuteranomaly','severity':100}, 'sRGB1')`) or DaltonLens. Check that each pair of module colours keeps a ΔE (CIEDE2000) of at least about 10 under deuteranopia, protanopia and tritanopia.
- **Contrast:** for each text label, compute the WCAG 2.x contrast ratio between text colour and underlying fill. Target ≥ 4.5:1 for small text and ≥ 3:1 for large text and graphical objects or adjacent face edges. These WCAG thresholds come from general knowledge and were not fetched this session.
- **Consistency lint:** keep a single `style.py`/`.mplstyle` or TikZ `\tikzset` with named colours (`BACKBONE`, `NECK`, `HEAD`, `OURS`), stroke widths and font sizes. Grep figure scripts for hard-coded hex or linewidth values that bypass it. Diff module-name strings in figures against the paper's `.tex`.
- **File size:** fail if a vector diagram PDF > 1 MB.

### Gaps
- No published, standard "figure linter" for ML papers was found. The pipeline above is assembled from generic tools (poppler `pdffonts`/`pdfimages`/`pdftoppm`, PyMuPDF, colorspacious), which are known to exist but whose documentation was not fetched this session.
- WCAG contrast thresholds and the colorspacious API are stated from general knowledge, not from sources retrieved here.
