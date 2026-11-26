"""Build the thesis DOCX from the capstone_drafts markdown, using the 17/11 report as the style template.

Usage: python build_docx.py [--template <docx>] [--out <docx>] [--no-src] [--show-changes]

- Styles (Heading 1-3, Normal, Caption, table/list styles, page setup) come from the template; its body is cleared.
- Markdown subset: # / ## / ### headings, paragraphs, '- ' bullets, '1. ' numbered items, GitHub tables, images ![caption](path),
  **bold**, *italic*, `code`.
- [src: ...] tags -> small grey text (dropped with --no-src). {{...}} placeholders -> yellow highlight.
- <!--changed: ...--> comments -> dropped, or rendered as small orange text with --show-changes.
Files are concatenated in ORDER (missing files are skipped and reported).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import docx
from docx.enum.text import WD_COLOR_INDEX
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
ORDER = ["front_matter.md", "ch1_introduction.md", "ch2_background.md", "ch3_method.md", "ch4a_perception.md",
         "ch4b_warning.md", "ch4c_comparison_a75.md", "ch5_deployment.md", "ch6_conclusion.md", "references.md",
         "appendix_amendments.md", "appendix_B_trace.md", "appendix_C_moved.md", "appendix_D_terms.md", "appendix_E_repro.md"]
TEMPLATE = r"C:/Users/Admin/Desktop/TASK 3/Capstone_Report_FA26AI71.docx"
INLINE = re.compile(r"(\[src:[^\]]+\]|<!--changed:.*?-->|\{\{[^}]*\}\}|\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)")
IMG = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
CITE = re.compile(r"(?<!src: )\[([A-Za-z][A-Za-z0-9_-]*|\d{1,2})\](?!\()")


def load_refs_map() -> dict:
    """refs_map.json (scripts/build_appendices.py): citation key -> number by first citation."""
    import json
    p = ROOT / "refs_map.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def clear_body(document) -> None:
    body = document.element.body
    for child in list(body):
        if child.tag.endswith("}sectPr"):
            continue
        body.remove(child)


def style_or(document, name: str, fallback: str = "Normal") -> str:
    names = {s.name for s in document.styles}
    return name if name in names else fallback


def add_runs(par, text: str, args) -> None:
    pos = 0
    for m in INLINE.finditer(text):
        if m.start() > pos:
            par.add_run(text[pos:m.start()])
        tok = m.group(0)
        if tok.startswith("[src:"):
            if not args.no_src:
                r = par.add_run(tok)
                r.font.size = Pt(7)
                r.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
        elif tok.startswith("<!--changed:"):
            if args.show_changes:
                r = par.add_run(" (" + tok[4:-3].strip() + ")")
                r.font.size = Pt(7)
                r.font.color.rgb = RGBColor(0xC0, 0x60, 0x00)
        elif tok.startswith("{{"):
            r = par.add_run(tok)
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        elif tok.startswith("**"):
            par.add_run(tok[2:-2]).bold = True
        elif tok.startswith("`"):
            r = par.add_run(tok[1:-1])
            r.font.name = "Consolas"
        else:
            par.add_run(tok[1:-1]).italic = True
        pos = m.end()
    if pos < len(text):
        par.add_run(text[pos:])


def add_table(document, rows: list[list[str]], args) -> None:
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c.strip()) for c in r)]
    if not rows:
        return
    ncol = max(len(r) for r in rows)
    t = document.add_table(rows=len(rows), cols=ncol)
    if "Table Grid" in {s.name for s in document.styles}:
        t.style = "Table Grid"
    for i, r in enumerate(rows):
        for j in range(ncol):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            add_runs(p, r[j].strip() if j < len(r) else "", args)
            for run in p.runs:
                run.font.size = Pt(9)
                if i == 0:
                    run.bold = True


REFS: dict = {}


def build(args) -> None:
    global REFS
    REFS = load_refs_map()
    document = docx.Document(args.template) if Path(args.template).is_file() else docx.Document()   # clean default style when the faculty template is absent
    clear_body(document)
    missing, n_par, n_tab, n_img = [], 0, 0, 0
    for name in ORDER:
        f = ROOT / name
        if not f.exists():
            missing.append(name)
            continue
        text_all = f.read_text(encoding="utf-8")
        if name != "references.md" and REFS:
            text_all = CITE.sub(lambda m: f"[{REFS[m.group(1)]}]" if m.group(1) in REFS else m.group(0), text_all)
        lines = text_all.splitlines()
        i = 0
        para_buf: list[str] = []

        def flush():
            nonlocal n_par
            if para_buf:
                text = " ".join(s.strip() for s in para_buf)
                p = document.add_paragraph(style=style_or(document, "Normal"))
                if text.startswith("Source:"):
                    add_runs(p, text, args)
                    for run in p.runs:
                        run.italic = True
                        run.font.size = Pt(8)
                else:
                    add_runs(p, text, args)
                n_par += 1
                para_buf.clear()

        while i < len(lines):
            line = lines[i]
            s = line.strip()
            if s.startswith(">"):                 # blockquote (Findings box, figure placeholder): render as normal text
                s = re.sub(r"^>\s?", "", s)
                line = s
            if s.startswith("<!--") and s.endswith("-->") and not s.startswith("<!--changed"):
                i += 1
                continue
            h = re.match(r"^(#{1,4})\s+(.*)$", s)
            if h:
                flush()
                lvl = min(len(h.group(1)), 3)
                document.add_heading(h.group(2).strip(), level=lvl)
            elif s.startswith("|"):
                flush()
                rows = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    rows.append([c for c in lines[i].strip().strip("|").split("|")])
                    i += 1
                add_table(document, rows, args)
                n_tab += 1
                continue
            elif (im := IMG.match(s)) is not None:
                flush()
                cap, path = im.groups()
                fp = (ROOT / path) if not Path(path).is_absolute() else Path(path)
                if fp.exists():
                    document.add_picture(str(fp), width=Cm(15))
                    n_img += 1
                else:
                    document.add_paragraph(f"{{{{MISSING_FIGURE: {path}}}}}")
                c = document.add_paragraph(style=style_or(document, "Caption"))
                add_runs(c, cap, args)
            elif re.match(r"^[-*]\s+", s):
                flush()
                p = document.add_paragraph(style=style_or(document, "List Bullet"))
                add_runs(p, re.sub(r"^[-*]\s+", "", s), args)
            elif re.match(r"^\d+\.\s+", s):
                flush()
                p = document.add_paragraph(style=style_or(document, "List Number"))
                add_runs(p, re.sub(r"^\d+\.\s+", "", s), args)
            elif not s:
                flush()
            else:
                para_buf.append(s)
            i += 1
        flush()
        document.add_page_break()
    document.save(args.out)
    print(f"wrote {args.out}: paragraphs={n_par} tables={n_tab} images={n_img} missing_files={missing}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=TEMPLATE)
    ap.add_argument("--out", default=str(ROOT / "FA26AI71_Thesis_AI_draft.docx"))
    ap.add_argument("--keep-src", action="store_true", help="show [src: ...] tags (default: dropped, Appendix B lists the sources)")
    ap.add_argument("--show-changes", action="store_true")
    a = ap.parse_args()
    a.no_src = not a.keep_src
    build(a)
