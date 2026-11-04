# Isometric and oblique geometry

## Isometric (system figures) - `figkit/iso.py`
World: +x lower right, +y lower left, +z up. matplotlib screen (y up):

    X = (x - y) * cos30 = (x - y) * 0.8660
    Y = z - (x + y) * sin30 = z - (x + y) * 0.5

True isometric projection (rotate 45 deg about z, tilt 35.264 deg) only adds a global factor 0.816: ignore it.
2:1 "game" dimetric uses 26.565 deg instead of 30 deg if crisper pixel edges are needed.

- Visible faces of a box: top, +x face, +y face. Draw +y face, then +x face, then top.
- Painter's order between objects: increasing (x + y), then z (`depth_key`). Icons composed of several boxes
  use consecutive keys (`_seq`) so parts of one icon stay in order.
- Platforms are drawn first (low z-order), then shadows below them, then floor arrows, then icons, then labels.
- Circles in a vertical plane (wheels, lenses): sample 36 points in that plane and project -> exact ellipse.
- Flat arrows on the floor: build shaft + head as a polygon in world coordinates, then project every vertex,
  so the head is foreshortened correctly (SVG markers would stay screen-aligned and look pasted on).
- Floor text (decal) reading along +x: text x-axis -> screen (cos30, -sin30), text up -> screen (cos30, sin30).
  The opposite sign mirrors the text. Decals are drawn as vector outlines (TextPath) at z just above the floor.
- Functional labels stay screen-aligned (never sheared), with a white halo, beside the icon bounding box.

## Oblique cabinet (tensor blocks) - `figkit/blocks3d.py`
Front face lower-left at (x, y), thickness t (channels) along x, height h (H), depth d (W) receding at
35 deg with factor 0.5:

    dx = 0.5 * d * cos35,  dy = 0.5 * d * sin35
    front = (x,y) (x+t,y) (x+t,y+h) (x,y+h)
    top   = (x,y+h) (x+t,y+h) (x+t+dx,y+h+dy) (x+dx,y+h+dy)
    side  = (x+t,y) (x+t+dx,y+dy) (x+t+dx,y+h+dy) (x+t,y+h)

Anchors: left = centre of the front's left edge, right = centre of the side face, top = centre of the top face,
bottom = centre of the front's bottom edge, above = above the label.

## Bugs found while building this skill (all handled in code)
- `FancyArrowPatch.get_path()` is in data coordinates, not display coordinates.
- Measure text extents before `savefig(dpi=300)`, or bounding boxes come out 3x too large.
- `cv.extent()` must include the apex of curved arrows or they get clipped.
- `paint-order="stroke"` halos are ignored by CairoSVG; matplotlib path effects work in PDF/SVG/PNG.
- The warning sign glyph is missing in many fonts: the `warning` icon draws "!" as polygons.
