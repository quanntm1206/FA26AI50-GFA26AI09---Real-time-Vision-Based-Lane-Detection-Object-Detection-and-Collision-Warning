"""Minimal Markdown -> docx export for the review package (headings, paragraphs, bullets, numbered items, pipe tables,
bold/code spans, images referenced by charts/*.png paths in the text are appended under the paragraph that cites them).
Usage: python md_to_docx.py Object_Review2_FA26AI71.md"""
import re, sys
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt

src = Path(sys.argv[1]).resolve(); base = src.parent
doc = Document(); doc.styles["Normal"].font.name = "Times New Roman"; doc.styles["Normal"].font.size = Pt(11)
inserted = set()


def add_runs(par, text):
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)", text):
        if not part:
            continue
        if part.startswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            par.add_run(part[1:-1]).italic = True
        else:
            par.add_run(part)


def add_images(text):
    for m in re.findall(r"charts/([A-Za-z0-9_]+\.png)", text):
        p = base / "charts" / m
        if p.exists() and m not in inserted:
            inserted.add(m); doc.add_picture(str(p), width=Inches(6.0)); doc.add_paragraph(f"Hình: {m}").italic = True


lines = src.read_text(encoding="utf-8").splitlines(); i = 0
while i < len(lines):
    ln = lines[i]
    if ln.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                rows.append(cells)
            i += 1
        t = doc.add_table(rows=len(rows), cols=max(len(r) for r in rows)); t.style = "Table Grid"
        for r, row in enumerate(rows):
            for c, cell in enumerate(row):
                par = t.cell(r, c).paragraphs[0]; add_runs(par, cell)
                for run in par.runs:
                    run.font.size = Pt(9.5)
                    if r == 0:
                        run.bold = True
        continue
    if ln.startswith("#"):
        level = len(ln) - len(ln.lstrip("#")); doc.add_heading(ln.lstrip("#").strip(), level=min(level, 4))
    elif ln.strip() == "---" or not ln.strip():
        pass
    elif re.match(r"^\s*[-*] ", ln):
        par = doc.add_paragraph(style="List Bullet"); add_runs(par, re.sub(r"^\s*[-*] ", "", ln)); add_images(ln)
    elif re.match(r"^\d+\. ", ln):
        par = doc.add_paragraph(style="List Number"); add_runs(par, re.sub(r"^\d+\. ", "", ln)); add_images(ln)
    else:
        par = doc.add_paragraph(); add_runs(par, ln); add_images(ln)
    i += 1
out = src.with_suffix(".docx"); doc.save(out); print(out, "images:", sorted(inserted))
