#!/usr/bin/env python3
"""Report what this machine can render with, as JSON. Run first in every session.

Usage: python scripts/check_env.py
"""
import importlib
import json
import platform
import shutil
import sys


def ver(mod):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "installed")
    except Exception:
        return None


def main():
    info = dict(python=sys.version.split()[0], os=platform.system(),
                matplotlib=ver("matplotlib"), numpy=ver("numpy"), pillow=ver("PIL"),
                pdflatex=shutil.which("pdflatex"), lualatex=shutil.which("lualatex"),
                inkscape=shutil.which("inkscape"))
    fonts = {}
    if info["matplotlib"]:
        sys.path.insert(0, __file__.rsplit("/", 1)[0].rsplit("\\", 1)[0])
        try:
            from figkit import style
            fonts = dict(sans=style.pick_font("sans"), serif=style.pick_font("serif"))
        except Exception as e:  # pragma: no cover
            fonts = dict(error=str(e))
    info["fonts"] = fonts
    ok = bool(info["matplotlib"] and info["numpy"])
    info["backend"] = "matplotlib" if ok else "unavailable"
    info["tikz_export"] = "compile" if info["pdflatex"] else "write .tex only (no pdflatex)"
    notes = []
    if not ok:
        notes.append("Install matplotlib + numpy (pip install matplotlib numpy) - the skill needs nothing else.")
    if fonts.get("sans", "").startswith("DejaVu"):
        notes.append("Only DejaVu fonts found; output is fine but install Liberation/Arial/Helvetica for a paper look.")
    if not info["pillow"]:
        notes.append("Pillow missing: check_figure.py will skip PNG checks.")
    info["notes"] = notes
    print(json.dumps(info, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
