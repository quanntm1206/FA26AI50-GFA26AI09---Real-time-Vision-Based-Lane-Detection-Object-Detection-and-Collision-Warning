"""figkit: code-only pseudo-3D figures for papers (matplotlib core, optional TikZ export)."""
from .canvas import Canvas
from . import style, blocks3d, iso, icons, export, tikz

__all__ = ["Canvas", "style", "blocks3d", "iso", "icons", "export", "tikz"]
