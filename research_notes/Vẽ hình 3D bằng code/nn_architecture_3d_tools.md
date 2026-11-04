# Code-only tools for 3D-block (feature-map cuboid) neural-network architecture figures

Scope: how to draw CVPR/ICCV/NeurIPS-style "3D tensor block" figures (ResNet-18 backbone, FPN neck, YOLO/CLRNet-style heads) purely by code, reproducible on Windows and Linux, with no AI image generation.

Research notes, 2026-11-04. Network limits: docs.blender.org, docs.pyvista.org and ctan.org could not be reached from this session, and the GitHub API was not authorised. Facts from those sites are therefore taken from GitHub-hosted source files or marked as gaps. Tags used below:
- **[local test]**: I ran the code in this session (Linux, Python 3.11, matplotlib 3.11.2).
- **[prior knowledge, unverified]**: this comes from my own background knowledge. I did not re-check it against a source in this session.

---

## Q1. PlotNeuralNet (HarisIqbal88/PlotNeuralNet): how it works, primitives, customisation, limitations, licence, maintenance, example

### Takeaway
PlotNeuralNet is a small Python layer that writes TikZ `\pic` calls into a `.tex` file, which you then compile with `pdflatex`. Its look (translucent coloured cuboids, banded "conv+ReLU" boxes, Ball sum nodes, arrows) is the de-facto standard for 3D-block figures. The tool is MIT-licensed and very popular, but it has been **unmaintained since Nov 2020**. It has no automatic layout, so every block's position is a hand-written coordinate or an anchor offset.

### Cited Findings
- The repo describes itself as "Latex code for making neural networks diagrams". It has ~25.1k stars, 3.1k forks, 70 open issues, 17 open PRs and only 58 commits. Licence: **MIT**. — [GitHub: PlotNeuralNet](https://github.com/HarisIqbal88/PlotNeuralNet)
- **Maintenance status:** the latest commits are "Merge pull request #93" (**Nov 6, 2020**), "add sum layer" (Oct 31, 2020) and PR merges on Aug 14, 2020. Nothing has been committed since. The README TODO still lists planned shapes such as "TruncatedPyramid" and "2DSheet". — [GitHub commits](https://github.com/HarisIqbal88/PlotNeuralNet/commits/master); [README](https://github.com/HarisIqbal88/PlotNeuralNet)
- **Install:**
  - Ubuntu 16.04: `texlive-latex-extra`.
  - Ubuntu 18.04: `texlive-latex-base texlive-fonts-recommended texlive-fonts-extra texlive-latex-extra`.
  - Windows: MiKTeX plus a bash environment (Git Bash or Cygwin).
  - Test with `cd pyexamples/ && bash ../tikzmake.sh test_simple`.

  — [README](https://github.com/HarisIqbal88/PlotNeuralNet)
- **Pipeline (`tikzmake.sh`):** runs `python $1.py`, which writes `$1.tex`. It then runs `pdflatex $1.tex`, deletes `.aux`/`.log`/`.vscodeLog` **and every `*.tex` file in the directory**, and opens the PDF with `open` or `xdg-open`. Caveat: this `rm *.tex` deletes hand-written `.tex` sources stored in the same folder. — [tikzmake.sh](https://raw.githubusercontent.com/HarisIqbal88/PlotNeuralNet/master/tikzmake.sh)
- **Python primitives** in `pycore/tikzeng.py`, with their default arguments:
  - `to_head(projectpath)`, `to_cor()`, `to_begin()`
  - `to_input(pathfile, to='(-3,0,0)', width=8, height=8, name="temp")`
  - `to_Conv(name, s_filer=256, n_filer=64, offset="(0,0,0)", to="(0,0,0)", width=1, height=40, depth=40, caption=" ")`
  - `to_ConvConvRelu(name, s_filer=256, n_filer=(64,64), …, width=(2,2), height=40, depth=40, caption=" ")`
  - `to_Pool(name, …, width=1, height=32, depth=32, opacity=0.5, caption=" ")` and `to_UnPool(...)`
  - `to_ConvRes(name, …, width=6, height=40, depth=40, opacity=0.2, caption=" ")`
  - `to_ConvSoftMax(...)` and `to_SoftMax(name, s_filer=10, …, width=1.5, height=3, depth=25, opacity=0.8, caption=" ")`
  - `to_Sum(name, offset, to, radius=2.5, opacity=0.6)`, which draws a **Ball**
  - `to_connection(of, to)` and `to_skip(of, to, pos=1.25)`, which draws a curved skip connection
  - `to_end()` and `to_generate(arch, pathname="file.tex")`

  `to_head` writes the preamble and imports `layers/`. `to_cor` defines a colour macro for each layer type. `to_begin` opens the `tikzpicture` and defines the connection styles. — [tikzeng.py](https://raw.githubusercontent.com/HarisIqbal88/PlotNeuralNet/master/pycore/tikzeng.py)
- **`Box.sty` keys:** `width, height, depth, scale (=.2), xlabel, ylabel, zlabel, caption, name, fill, opacity (=0.4)`. Default `fill` is `rgb:red,5;green,5;blue,5;white,15`. — [layers/Box.sty](https://raw.githubusercontent.com/HarisIqbal88/PlotNeuralNet/master/layers/Box.sty)
- **How Box.sty draws the 3D look:**
  - It defines 8 corner coordinates (a)–(h) in (x,y,z), scaled by `scale`.
  - It fills the front face (d-a-b-c) and the top face (d-a-h-e) with `fill` at `fill opacity`.
  - The right/east face (d-e-f-c) is drawn **only for the last sub-box**.
  - Hidden back edges (f-g, b-g, h-g) are drawn as densely dashed, semi-transparent lines.
  - `width` can be a list, which gives several adjacent slabs, e.g. conv-conv.

  — [layers/Box.sty](https://raw.githubusercontent.com/HarisIqbal88/PlotNeuralNet/master/layers/Box.sty)
- **`RightBandedBox.sty`** adds two keys to Box: `bandfill` (default `rgb:…white,5`) and `bandopacity` (=0.6). It shades a band over the right third of the front, top and east faces, which is the conv+ReLU look. Outlines are redrawn with `fill opacity=0` so edges stay visible. — [layers/RightBandedBox.sty](https://raw.githubusercontent.com/HarisIqbal88/PlotNeuralNet/master/layers/RightBandedBox.sty)
- **Raw-LaTeX usage (U-Net example):**
  - Preamble: `\documentclass[border=8pt, multi, tikz]{standalone}`, `\subimport{../../layers/}{init}`, `\usetikzlibrary{positioning}`.
  - Colours: `\def\ConvColor{rgb:yellow,5;red,2.5;white,5}`, `\def\PoolColor{rgb:red,1;black,0.3}`, `\def\SoftmaxColor{rgb:magenta,5;black,7}`.
  - Block: `\pic[shift={(0,0,0)}] at (0,0,0) {RightBandedBox={name=cr1, xlabel={{"64","64"}}, zlabel=I, fill=\ConvColor, bandfill=\ConvReluColor, height=40, width={2,2}, depth=40}};`
  - Anchors such as `(cr4-east)`, `(cr4-northeast)`, `(cr4-top)` and `(cat4-north)` are used for arrows.
  - Skip connection: `\draw [copyconnection] (cr4-northeast) -- node {\copymidarrow}(cr4-top) -- node {\copymidarrow}(cat4-top) -- node {\copymidarrow} (cat4-north);`
  - Style: `\tikzstyle{connection}=[ultra thick,every node/.style={sloped,allow upside down},draw=\edgecolor,opacity=0.7]`.

  — [examples/Unet/Unet.tex](https://raw.githubusercontent.com/HarisIqbal88/PlotNeuralNet/master/examples/Unet/Unet.tex)
- Other tool round-ups describe PlotNeuralNet as a Python API that "outputs LaTeX and you must have a LaTeX distribution installed". — [LibHunt PlotNeuralNet alternatives (Feb 2023)](https://www.libhunt.com/r/PlotNeuralNet)

### Inferences
- **Customising colours:** append raw strings to `arch` after `to_cor()`, for example `r"\def\ConvColor{rgb:blue,2;white,5}"`, or pass `fill=` and `bandfill=` directly in hand-written `\pic` calls. Opacity is set with `opacity=` and `bandopacity=`.
- **Scaling:** `width` is the channel thickness, `height` is H and `depth` is W, all multiplied by `scale=.2`. Captions come from the `caption` argument. `n_filer` becomes `xlabel` (channels) and `s_filer` becomes `zlabel` (spatial size).
- **FPN / multi-branch layouts:** `to=` takes any TikZ anchor and `offset=` is a 3D shift. A second row can therefore be placed with e.g. `to="(c3-east)", offset="(0,8,0)"`, and the top-down and lateral arrows drawn with extra raw `\draw[connection] (p5-west) -- (p4-east);` strings. No FPN example ships with the repo.
- **Windows:** you do not need `tikzmake.sh` or bash. Run `python my_arch.py` then `pdflatex my_arch.tex`. MiKTeX installs missing packages on the fly. This also avoids the `rm *.tex` trap.
- **Why it looks 3D [prior knowledge, unverified]:** TikZ's default unit vector for the z axis is (−3.85 mm, −3.85 mm), which is a built-in oblique projection. PlotNeuralNet places boxes in (x,y,z) and inherits that projection. This would match the observation that Box.sty sets no projection itself.
- **Limitations:**
  - It is stale: no commits for 6 years and 70 open issues.
  - Layout is manual, with no graph input.
  - Shading comes from translucency rather than real per-face light/dark tones. Faces are a single colour with `fill opacity`, so you get the "glassy" look, not a lit top and dark side.
  - Back edges are dashed. Overlapping translucent blocks can look muddy.
  - It requires a TeX install.

### Gaps
- I could not verify the full set of anchor names (e.g. whether `-south`, `-west` and `-anchor` exist on every pic) from the parts of `Box.sty` I could fetch. Check the `.sty` before relying on them.
- No maintained official fork was identified. Search results did not surface one.

---

## Q2. Other options: which give a real 3D look and which are 2D only

### Takeaway
Tools that give a true 3D-block look:
- PlotNeuralNet and raw TikZ (vector, oblique)
- NN-SVG "AlexNet" style (Three.js, browser-only)
- visualkeras `layered_view` (volumetric pseudo-3D, Keras-only, raster)
- matplotlib (2D oblique patches or `mplot3d`)
- PyVista/VTK and Blender (real 3D renderers)

Graphviz-based tools (torchview, hiddenlayer) and Netron are **2D node-graph only**. For a reproducible, fully scripted, vector, cross-platform pipeline, the best choices are hand-rolled oblique cuboids in **matplotlib** (pure Python, no TeX) and **PlotNeuralNet/TikZ** (if you already build the paper in LaTeX).

### Cited Findings
- **NN-SVG** (alexlenail):
  - Three styles: FCNN and LeNet, both rendered with D3, and **AlexNet-style deep nets rendered with Three.js** (3D cuboids).
  - Exports drawings to **SVG** only.
  - The README documents no CLI or API.
  - MIT licence, ~5.7k stars, 20 open issues.
  - Citable: LeNail (2019), *JOSS* 4(33):747, doi:10.21105/joss.00747.

  — [GitHub: NN-SVG](https://github.com/alexlenail/NN-SVG)
- **visualkeras** (paulgavrikov):
  - Supports `tf.keras` ("supported") and standalone Keras ("mostly supported"), Python 3.9+, MIT, ~661 stars.
  - Renderers: `layered`, `graph`, `functional`, `lenet`.
  - The README shows no PyTorch support.

  — [GitHub: visualkeras](https://github.com/paulgavrikov/visualkeras)
- **`layered_view` signature** (current master):
  - `to_file, min_z=20, min_xy=20, max_z=400, max_xy=2000, scale_z=1.5, scale_xy=4, type_ignore, index_ignore, color_map, one_dim_orientation='z'`
  - `draw_volume=True, draw_reversed, spacing=10, draw_funnel=True, shade_step=10, legend, font, show_dimension=False`
  - `sizing_mode='accurate', dimension_caps, relative_base_size, connector_fill, connector_width`
  - `layered_groups, logo_groups, styles`
  - keyword-only: `options: LayeredOptions, preset`

  It returns a PIL `Image`, i.e. **raster output** (PNG). Its docstring says it is "best suited to sequential or effectively linear models". — [visualkeras/layered.py](https://raw.githubusercontent.com/paulgavrikov/visualkeras/master/visualkeras/layered.py)
- **torchview:**
  - Produces a graphviz `Digraph` of modules, tensors and functions with input/output shapes.
  - Key options: `draw_graph(model, input_size=…, device='meta', expand_nested, depth=3, graph_dir (TB/LR/BT/RL), roll, save_graph, filename, directory)`.
  - ~1.1k stars and 29 open issues; it describes itself as "actively developed".
  - **2D flowchart, no 3D blocks.**

  — [GitHub: torchview](https://github.com/mert-kurttutan/torchview)
- **Raw TikZ example:** PetarV-/TikZ includes a convolutional-autoencoder figure "leveraging 3D cubes … to illustrate the differences in feature map sizes and counts". This is a good template for hand-written TikZ cuboids. — [PetarV-/TikZ: Convolutional autoencoder](https://github.com/PetarV-/TikZ/blob/master/Convolutional%20autoencoder)
- **matplotlib `mplot3d`:**
  - Signatures in matplotlib 3.11.2: `Axes3D(fig, …, elev=30, azim=-60, roll=0, proj_type='persp', focal_length=None, box_aspect=None, computed_zorder=True)`, `set_proj_type(proj_type, focal_length=None)` and `Poly3DCollection(verts, zsort='average', shade=False, lightsource=None, axlim_clip=False)`. — [local test]
  - `shade` and `lightsource` were added in matplotlib 3.7. Shading only applies when facecolors or edgecolors are given. — [matplotlib Poly3DCollection docs](https://matplotlib.org/stable/api/_as_gen/mpl_toolkits.mplot3d.art3d.Poly3DCollection.html)
  - Z-ordering uses `zsort` ('average'/'min'/'max') over the projected vertex depths. This is a painter's algorithm per polygon, so it can mis-order intersecting or adjacent faces. — [matplotlib Poly3DCollection docs](https://matplotlib.org/stable/api/_as_gen/mpl_toolkits.mplot3d.art3d.Poly3DCollection.html); [matplotlib PR #14508 (computed_zorder discussion)](https://github.com/matplotlib/matplotlib/pull/14508)
- **PyVista/VTK:** `Plotter.save_graphic(filename, *, title='PyVista Export', raster=True, painter=True)` exports **.svg, .eps, .ps, .pdf, .tex**. `raster=True` "attempts to write 3D properties as a raster image". `image_scale` multiplies `window_size` for high-resolution screenshots. — [pyvista/plotting/plotter.py](https://raw.githubusercontent.com/pyvista/pyvista/main/pyvista/plotting/plotter.py)
- **Blender:**
  - Headless use is `blender -b -P script.py -- --your-args`. Arguments after `--` are left to the script, and rendering is done with `bpy.ops.render.render(write_still=True)`. This comes from Blender's own background-job template, which is an old/archived version.
  - Argument order matters: a `.blend` file given after `--python` is opened after the script runs.

  — [Blender background_job template (archive)](https://projects.blender.org/archive/blender-archive/src/commit/2c71b12998e380ff191b9cb94de22685595afaac/release/scripts/scripttemplate_background_job.py); [polygoniq Renderset: headless rendering](https://docs.polygoniq.com/renderset/2.0.0/advanced_topics/headless_rendering/)
- **modelviz-ai** (PyPI) claims "publication-ready" diagrams from PyTorch and Keras models. Its 3D mode uses Three.js, with a Plotly 3D fallback, and it needs Python 3.10+. Its maintenance and output quality were not verified. — [PyPI: modelviz-ai](https://pypi.org/project/modelviz-ai/)
- **ManimML** (Manim-based) targets *animations* of ML concepts. draw_convnet is a 2D Python CNN drawer. — [search summary: How to draw NN diagrams](https://conceptviz.app/blog/how-to-draw-neural-network-architecture-diagram-guide); [Kaggle: Awesome drawing tools](https://www.kaggle.com/discussions/getting-started/253300)

### Inferences
Comparison matrix, based on the findings above plus my own judgement:

| Tool | Real 3D-block look? | Scriptable | Vector out | Maintained | Notes |
|---|---|---|---|---|---|
| PlotNeuralNet (TikZ) | Yes (oblique, translucent) | Python → .tex | PDF (native) | **Stale (last commit 2020)** | Needs TeX. Manual coordinates. MIT. |
| Raw TikZ (+`3d` lib / tikz-3dplot) | Yes (oblique/ortho) | .tex | PDF | TikZ itself is maintained | Full control. Steeper learning curve. |
| NN-SVG | Yes (AlexNet style, Three.js) | **No API** (browser UI; could be driven by a headless browser) | SVG | Low activity (not verified) | Good for quick drafts. Hard to reproduce exactly. |
| visualkeras | Pseudo-3D volumes (`draw_volume`) | Yes (Python) | **Raster only (PIL)** | Active (new options API) | Keras/TF models only. Linear models. |
| matplotlib, 2D oblique patches | Yes (cuboids drawn as 3 polygons) | Yes | PDF/SVG exact | Yes | **Recommended no-TeX path** (see Q5). |
| matplotlib `mplot3d` | Yes (true ortho/persp) | Yes | PDF/SVG, but z-sort artefacts | Yes | Use `proj_type='ortho'`. Watch depth sorting. |
| PyVista/VTK | Yes (lit 3D) | Yes | SVG/PDF via GL2PS; usually raster-embedded | Active | Overkill. Text/arrows less paper-like. |
| Blender bpy | Yes (photoreal) | Yes (`-b -P`) | Raster (PNG). Vector via Freestyle SVG, not verified | Active | Heavy. Best for "hero" figures only. |
| torchview / hiddenlayer / Netron | **No, 2D graphs** | torchview/hiddenlayer yes; Netron is an interactive viewer | SVG/PDF via Graphviz | torchview active; hiddenlayer likely stale | Good for checking topology, not for paper figures. |

- Detection and lane architectures such as ResNet-18 + FPN + YOLO or CLRNet heads are multi-branch DAGs. visualkeras `layered_view` (linear-only) and NN-SVG (linear stacks) cannot express the FPN top-down/lateral paths well. PlotNeuralNet, raw TikZ and matplotlib can, because you place blocks at arbitrary coordinates.

### Gaps
- I could not fetch the Blender manual (docs.blender.org blocked) for the current engine identifiers. My understanding [prior knowledge, unverified]: `scene.render.engine` takes 'CYCLES', 'BLENDER_EEVEE_NEXT' (in 4.2+) or 'BLENDER_WORKBENCH'. Eevee in `-b` mode needs a GPU/OpenGL context, while Cycles on CPU works headless anywhere.
- I could not confirm the current release dates or maintenance of NN-SVG, hiddenlayer and Netron (GitHub API not authorised). My understanding [prior knowledge, unverified]: hiddenlayer has had no meaningful release since about 2020, and Netron is actively maintained but is a model viewer, not a figure tool.
- tikz-3dplot details (CTAN blocked). My understanding [prior knowledge, unverified]: `\tdplotsetmaincoords{θ}{φ}` plus a `tdplot_main_coords` style give a rotated orthographic view. TikZ's `3d` library offers `canvas is xy plane at z=…` for drawing on faces. TikZ has a `perspective` library for true vanishing-point perspective. None of these was verified in this session.

---

## Q3. How to get a convincing 3D look

### Takeaway
Use an **oblique (cabinet) or isometric/orthographic projection, not true perspective**. Shade each face from one fixed light direction: lighter top, base front, darker side. Use thin, darker same-hue edges, mostly opaque fills, log-scaled channel thickness and sqrt- or log-scaled spatial size, `C×H×W` labels under or over each block, and arrows that attach to face centres and never cross text.

### Cited Findings
- PlotNeuralNet's convention is: **x = channel thickness (`width`)**, **y = H (`height`)**, **z = W (`depth`)**, with uniform `scale=.2`. Its 3D cue is translucent fill (`opacity` 0.4 by default) plus dashed hidden edges, not per-face shading. — [Box.sty](https://raw.githubusercontent.com/HarisIqbal88/PlotNeuralNet/master/layers/Box.sty)
- visualkeras exposes the same scaling ideas as parameters:
  - `scale_xy` and `scale_z`, with `min_*` and `max_*` caps
  - `sizing_mode` (default 'accurate') and `dimension_caps`
  - `shade_step`, which shades faces progressively darker
  - `draw_volume` (3D versus flat)
  - `show_dimension`

  — [visualkeras/layered.py](https://raw.githubusercontent.com/paulgavrikov/visualkeras/master/visualkeras/layered.py)
- matplotlib `mplot3d` supports `proj_type='ortho'` (orthographic) versus the default `'persp'`, with optional `focal_length`. `Poly3DCollection(shade=True, lightsource=LightSource(...))` gives automatic per-face lighting. — [local test]; [matplotlib Poly3DCollection docs](https://matplotlib.org/stable/api/_as_gen/mpl_toolkits.mplot3d.art3d.Poly3DCollection.html)
- Visual check of the Q5 script [local test]:
  - A 35° receding axis with 0.5 foreshortening (cabinet projection) reads clearly as 3D.
  - Shading factors of top ×1.35 (toward white) and side ×0.75 (toward black) give a consistent top-left light.
  - Edges at 0.45× the base colour, 0.5 pt wide, keep the blocks crisp at column width.

### Inferences
Practical rules, synthesised:
1. **Projection:**
   - *Oblique/cabinet* (front face true-shape, depth axis at 30–45° and ×0.5) is what most papers use. It keeps C×H front faces rectangular, which makes them easy to label.
   - *Isometric* (30°/30°) looks more "engineered" but distorts all faces.
   - *Perspective* makes same-size tensors look different sizes, so avoid it for quantitative figures.
2. **Light:** use one direction for the whole figure, usually top-left. The top face is lightest, the front is the base tone and the side is darkest. Use the same factors for every block so that colour encodes only layer type.
3. **Opacity:** use opaque fills (alpha 1) when blocks sit side by side, because the painter's order is then trivial if you draw left to right and bottom to top. Keep translucency (0.3–0.6, the PlotNeuralNet style) for pooling or "virtual" tensors, or to show a block hidden behind another.
4. **Scaling:**
   - Channel thickness ∝ log2(C), so 3 → 512 channels maps to a ~5.5× range instead of 170×.
   - Spatial side ∝ √S or log S, so a 320 px input is not 32× taller than 10 px C5.
   - State in the caption that sizes are not to scale, or label exact `C×H×W` on each block.
5. **Labels:** write `C×H×W` under the front face, or above it for an upper (FPN) row. Use ×, not x. Use a 6–7 pt font at final print size, and the same font family as the paper (Times or Linux Libertine for CVPR; set rcParams accordingly).
6. **Arrows:** start and end at face centres (the right side of one block to the left face of the next). Use colour to separate main flow (dark grey) from neck paths (blue). Mark merges with ⊕ circles. Route long arrows above label boxes (see the `above` anchor in Q5). Avoid arrows behind translucent blocks.
7. **Colour:** use 4–6 muted hues, one per layer family (input, stem, residual stage, FPN, head). Make sure they are distinguishable in greyscale and by colour-blind readers.

### Gaps
- I found no authoritative published style guide (e.g. from CVPR) on projection or shading conventions for these figures. The rules above are synthesis and practice, not citations.

---

## Q4. Outputs: native vector PDF/SVG, 300 dpi PNG, font embedding

### Takeaway
- PlotNeuralNet/TikZ and matplotlib produce true vector PDF.
- matplotlib also writes SVG, and a 300 dpi PNG with one `savefig(dpi=300)`.
- NN-SVG gives SVG only.
- visualkeras gives raster only.
- PyVista's vector export usually embeds raster 3D.
- Blender is raster.

For conference camera-ready, use PDF with embedded TrueType (Type 42) fonts. Avoid Type 3 fonts.

### Cited Findings
- PlotNeuralNet compiles with `pdflatex` to PDF. The `standalone` class with `border=8pt` gives a tightly cropped figure PDF. — [tikzmake.sh](https://raw.githubusercontent.com/HarisIqbal88/PlotNeuralNet/master/tikzmake.sh); [Unet.tex](https://raw.githubusercontent.com/HarisIqbal88/PlotNeuralNet/master/examples/Unet/Unet.tex)
- NN-SVG export format is SVG. — [NN-SVG](https://github.com/alexlenail/NN-SVG)
- visualkeras `layered_view(...)` returns a PIL `Image` and writes it via `to_file`, so it is raster. — [layered.py](https://raw.githubusercontent.com/paulgavrikov/visualkeras/master/visualkeras/layered.py)
- PyVista `save_graphic` writes .svg/.eps/.ps/.pdf/.tex. `raster=True` (the default) rasterises the 3D content inside the vector file. — [plotter.py](https://raw.githubusercontent.com/pyvista/pyvista/main/pyvista/plotting/plotter.py)
- matplotlib results from the Q5 script [local test]:
  - `rcParams["pdf.fonttype"]=42` produced a PDF whose font object is `/Subtype /CIDFontType2 /BaseFont /BWTPYB+DejaVuSans`, i.e. an embedded, subsetted TrueType font, not Type 3.
  - `savefig("x.png", dpi=300)` produced a PNG tagged 300 dpi (1472×858 px for a 7.0×3.4 in figure after `bbox_inches="tight"`).
  - `svg.fonttype="none"` keeps text as editable `<text>`.

### Inferences
- **TikZ PDF → PNG:**
  - `pdftoppm -r 300 -png fig.pdf fig` (poppler; available on Linux and in MiKTeX/TeX Live on Windows)
  - or `magick -density 300 fig.pdf fig.png`
  - or `\documentclass[convert={density=300}]{standalone}` with `-shell-escape`

  [prior knowledge, unverified]
- **TikZ font embedding:** pdflatex embeds Type 1 fonts by default when `cm-super` or `lmodern` is installed. Run `pdffonts fig.pdf` to check that every font says "emb yes" [prior knowledge, unverified].
- **matplotlib font matching:** to match the paper font, set `font.family` to `"Times New Roman"` or `"STIXGeneral"`, or use `text.usetex=True`, which requires TeX.

### Gaps
- I did not verify that Blender's Freestyle SVG exporter is usable for vector output in current Blender (manual unreachable).

---

## Q5. Concrete minimal example code: ResNet-18 stack + FPN branch

### Takeaway
Two working recipes:
- **(A) matplotlib oblique cuboids:** pure Python, vector PDF/SVG plus 300 dpi PNG, works the same on Windows and Linux. I tested it in this session.
- **(B) PlotNeuralNet:** same structure in TikZ. Not compiled here because no TeX is installed in this sandbox.

### Cited Findings
- Recipe A ran successfully [local test].
  - Environment: Python 3.11, matplotlib 3.11.2, no other dependencies.
  - Outputs: `resnet_fpn.pdf` (13 KB, embedded TrueType), `resnet_fpn.svg` (19 KB) and `resnet_fpn.png` (300 dpi).
  - The rendered figure shows the ResNet-18 stages Input 3×320×800 → Stem 64×80×200 → C2 64×80×200 → C3 128×40×100 → C4 256×20×50 → C5 512×10×25.
  - It shows FPN P3/P4/P5 at 64 channels with 1×1 lateral arrows, top-down "up×2 ⊕" merges, and a CLRNet-style lane head fed by P3–P5.
- Recipe B uses only the API signatures and `\pic` syntax documented above. — [tikzeng.py](https://raw.githubusercontent.com/HarisIqbal88/PlotNeuralNet/master/pycore/tikzeng.py); [Unet.tex](https://raw.githubusercontent.com/HarisIqbal88/PlotNeuralNet/master/examples/Unet/Unet.tex)

#### (A) matplotlib, tested

```python
"""ResNet-18 backbone + FPN neck as 3D feature-map cuboids (oblique/cabinet projection).
Pure matplotlib 2D patches -> exact vector PDF/SVG, no mplot3d z-sorting problems.
Run:  python resnet_fpn_3d.py   -> resnet_fpn.pdf / .svg / .png (300 dpi)
"""
import math
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, Circle
from matplotlib.colors import to_rgb

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,   # embed TrueType (Type 42), not Type 3
    "svg.fonttype": "none",                  # keep text as text in SVG
    "font.family": "DejaVu Sans", "font.size": 7,
})

ANGLE = math.radians(35)   # receding-axis angle of the oblique projection
K = 0.5                    # cabinet foreshortening of the depth axis

def shade(color, f):
    """f>1 lightens toward white, f<1 darkens toward black."""
    r, g, b = to_rgb(color)
    if f >= 1:
        return tuple(c + (1 - c) * (f - 1) for c in (r, g, b))
    return tuple(c * f for c in (r, g, b))

def cuboid(ax, x, y, t, h, d, color, label=None, alpha=1.0, z=1, label_pos="bottom"):
    """Front face lower-left at (x, y); t = thickness (channels, along x),
    h = height (H), d = receding depth (W). Light comes from top-left."""
    dx, dy = K * d * math.cos(ANGLE), K * d * math.sin(ANGLE)
    front = [(x, y), (x + t, y), (x + t, y + h), (x, y + h)]
    top   = [(x, y + h), (x + t, y + h), (x + t + dx, y + h + dy), (x + dx, y + h + dy)]
    side  = [(x + t, y), (x + t + dx, y + dy), (x + t + dx, y + h + dy), (x + t, y + h)]
    edge = dict(ec=shade(color, 0.45), lw=0.5, alpha=alpha, zorder=z, joinstyle="round")
    ax.add_patch(Polygon(front, fc=color, **edge))                 # base tone
    ax.add_patch(Polygon(top,   fc=shade(color, 1.35), **edge))    # lighter top
    ax.add_patch(Polygon(side,  fc=shade(color, 0.75), **edge))    # darker side
    if label and label_pos == "bottom":
        ax.text(x + t / 2, y - 0.25, label, ha="center", va="top", fontsize=6)
    elif label:                                   # above the top face
        ax.text(x + t / 2 + dx / 2, y + h + dy + 0.2, label, ha="center", va="bottom", fontsize=6)
    # anchors for arrows
    return dict(left=(x, y + h / 2), right=(x + t + dx / 2, y + h / 2 + dy / 2),
                top=(x + t / 2 + dx / 2, y + h + dy / 2), bottom=(x + t / 2, y),
                center=(x + t / 2 + dx / 2, y + h / 2 + dy / 2),
                above=(x + t / 2 + dx / 2, y + h + dy + 1.15))

def arrow(ax, p, q, color="0.25", rad=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7, lw=0.8,
                                 color=color, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=1, shrinkB=1, zorder=5))

# --- scaling rules: log2 for channels, sqrt-ish for spatial size ---------------
thick = lambda C: 0.18 * math.log2(C)           # 3 ch -> 0.29, 512 ch -> 1.62
side_ = lambda S: 0.9 * S ** 0.5 / 4            # 320 -> 4.0, 10 -> 0.71

COL = dict(inp="#BDBDBD", stem="#F4C27A", res="#F49A7A", fpn="#8DB6E8", head="#A8D5A2")

fig, ax = plt.subplots(figsize=(7.0, 3.4))      # ~ two-column CVPR figure width
ax.set_aspect("equal"); ax.axis("off")

H, W = 320, 800                                  # e.g. CULane-style input (CLRNet)
stages = [("Input", 3, H, W, "inp"), ("Stem", 64, H // 4, W // 4, "stem"),
          ("C2", 64, H // 4, W // 4, "res"), ("C3", 128, H // 8, W // 8, "res"),
          ("C4", 256, H // 16, W // 16, "res"), ("C5", 512, H // 32, W // 32, "res")]
x, base_y, anchors = 0.0, 0.0, {}
for name, C, h, w, key in stages:
    t, hh, dd = thick(C), side_(h), side_(w)
    y = base_y - hh / 2                          # vertically centre the stack
    anchors[name] = cuboid(ax, x, y, t, hh, dd, COL[key],
                           label=f"{name}\n{C}×{h}×{w}")
    x += t + K * dd * math.cos(ANGLE) + 0.9
for a, b in zip(stages, stages[1:]):
    arrow(ax, anchors[a[0]]["right"], anchors[b[0]]["left"])

# --- FPN neck (top-down + lateral 1x1), drawn on a row above ---------------------
fpn_y = 5.2
P = {}
for name, src, s in [("P3", "C3", 8), ("P4", "C4", 16), ("P5", "C5", 32)]:
    sx = anchors[src]["left"][0]
    hh, dd = side_(H // s), side_(W // s)
    P[name] = cuboid(ax, sx, fpn_y - hh / 2, thick(64), hh, dd, COL["fpn"],
                     label=f"{name}\n64×{H//s}×{W//s}", label_pos="top")
    arrow(ax, anchors[src]["top"], P[name]["bottom"], color="#1f5fa8")    # lateral 1×1
    ax.text(anchors[src]["top"][0] + 0.1, (anchors[src]["top"][1] + fpn_y) / 2 - 0.6,
            "1×1", fontsize=5.5, color="#1f5fa8")
for hi, lo in [("P5", "P4"), ("P4", "P3")]:                               # top-down: up2x then add
    (x1, y1), (x0, y0) = P[hi]["left"], P[lo]["right"]
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    arrow(ax, (x1, y1), (mx + 0.25, my), color="#1f5fa8", style="-")
    arrow(ax, (mx - 0.25, my), (x0, y0), color="#1f5fa8")
    ax.add_patch(Circle((mx, my), 0.25, fc="white", ec="#1f5fa8", lw=0.7, zorder=6))
    ax.text(mx, my, "+", ha="center", va="center", fontsize=7, color="#1f5fa8", zorder=7)
    ax.text(mx, my - 0.45, "up×2", ha="center", va="top", fontsize=5, color="#1f5fa8")

# --- head --------------------------------------------------------------------------
hx = P["P5"]["right"][0] + 1.6
head = cuboid(ax, hx, fpn_y - 0.9, 0.5, 1.8, 2.4, COL["head"], label="Lane head\n(ROIGather)")
arrow(ax, P["P5"]["right"], head["left"], color="0.35")
for p in ("P3", "P4"):                        # route over the labels so nothing crosses text
    arrow(ax, P[p]["above"], head["top"], color="0.35", rad=-0.25)

ax.autoscale_view(); ax.margins(0.02)
for ext in ("pdf", "svg"):
    fig.savefig(f"resnet_fpn.{ext}", bbox_inches="tight", pad_inches=0.02)
fig.savefig("resnet_fpn.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
```

How to adapt it to a YOLO-style head: replace the single head cuboid with three small cuboids, one per P-level (e.g. `(4+1+num_classes)×A` channels). To show a translucent pooling or "virtual" tensor, call `cuboid(..., alpha=0.4)`.

#### (B) PlotNeuralNet, same figure (not compiled in this session)

Put this file in `PlotNeuralNet/pyexamples/resnet_fpn.py`. Run it with `python resnet_fpn.py && pdflatex resnet_fpn.tex` on either OS.

```python
import sys; sys.path.append('../')
from pycore.tikzeng import *

# (name, C, H, W) for ResNet-18 at 320x800 input; sizes log/sqrt-scaled by hand
arch = [
    to_head('..'), to_cor(), to_begin(),
    r"\def\FpnColor{rgb:blue,2;green,1;white,5}",          # extra colour
    to_Conv("stem", s_filer="80x200", n_filer=64,  offset="(0,0,0)", to="(0,0,0)",
            width=2, height=36, depth=60, caption="Stem"),
    to_Conv("c2", s_filer="80x200", n_filer=64,  offset="(2,0,0)", to="(stem-east)",
            width=2, height=36, depth=60, caption="C2"),
    to_Conv("c3", s_filer="40x100", n_filer=128, offset="(2,0,0)", to="(c2-east)",
            width=3, height=26, depth=44, caption="C3"),
    to_Conv("c4", s_filer="20x50",  n_filer=256, offset="(2,0,0)", to="(c3-east)",
            width=4, height=18, depth=30, caption="C4"),
    to_Conv("c5", s_filer="10x25",  n_filer=512, offset="(2,0,0)", to="(c4-east)",
            width=5, height=12, depth=20, caption="C5"),
    to_connection("stem", "c2"), to_connection("c2", "c3"),
    to_connection("c3", "c4"),   to_connection("c4", "c5"),
    # FPN row: same x as backbone stage, shifted up in y
    r"""\pic[shift={(0,9,0)}] at (c3-west) {Box={name=p3,caption=P3,xlabel={{64,}},zlabel=40x100,fill=\FpnColor,height=26,width=2,depth=44}};""",
    r"""\pic[shift={(0,9,0)}] at (c4-west) {Box={name=p4,caption=P4,xlabel={{64,}},zlabel=20x50,fill=\FpnColor,height=18,width=2,depth=30}};""",
    r"""\pic[shift={(0,9,0)}] at (c5-west) {Box={name=p5,caption=P5,xlabel={{64,}},zlabel=10x25,fill=\FpnColor,height=12,width=2,depth=20}};""",
    # lateral 1x1 (vertical) and top-down (right-to-left) arrows
    r"\draw [connection] (c3-north) -- node {\midarrow} (p3-south);",
    r"\draw [connection] (c4-north) -- node {\midarrow} (p4-south);",
    r"\draw [connection] (c5-north) -- node {\midarrow} (p5-south);",
    r"\draw [connection] (p5-west) -- node {\midarrow} (p4-east);",
    r"\draw [connection] (p4-west) -- node {\midarrow} (p3-east);",
    to_end(),
]

if __name__ == '__main__':
    to_generate(arch, 'resnet_fpn.tex')
```

### Inferences
- Recipe A is the safer default for a Windows plus Linux team. It needs only `pip install matplotlib` and produces identical output on both systems. Every block is a plain Python call, so a data-driven list (e.g. read the channel and stride table from the PyTorch model with a forward hook or `torchinfo`) can generate the figure automatically.
- Recipe B is preferable when the paper is in LaTeX and you want TikZ fonts to match the body text. Its costs are the stale upstream and the manual tuning of `offset` and `shift`.
- The `+` merge nodes in B can be added with `to_Sum("add4", offset="(…)", to="(p4-east)", radius=1.5)`, which uses PlotNeuralNet's Ball primitive.

### Gaps
- Recipe B was **not compiled** because there is no TeX in the sandbox. Two things are unverified:
  - whether anchors `-north`, `-south` and `-west` exist on `Box` (`-east`, `-north`, `-top` and `-northeast` are confirmed by the U-Net example);
  - whether `\midarrow` is defined in `layers/init.tex`. `\copymidarrow` is defined inline in Unet.tex.

  If either is missing, substitute `-top` or `(p3-anchor)` coordinates, or define `\newcommand{\midarrow}{\tikz \draw[-Stealth,line width=0.8mm,draw=\edgecolor] (-0.3,0)--++(0.3,0);}`.
