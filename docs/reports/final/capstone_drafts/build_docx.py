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
import json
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


SRC_TAG = re.compile(r"\[src:\s*([^\]]+)\]")


def _label(spec: str) -> str | None:
    """Readable name of the file or protocol key behind one [src: ...] tag (no repository paths in the printed report)."""
    path, _, loc = spec.strip().partition("#")
    path = path.strip().strip("`")
    m = re.search(r"amendment_(\d+[a-z]?)", loc)
    if "app_fps_protocol" in path:
        if m:
            return f"protocol amendment {m.group(1)}"
        if "stats_plan" in loc:
            return "statistics plan of the protocol"
        return "registered protocol"
    known = {"score_reviewed_b3": "final A73 score (amendment 75)", "score_reviewed": "A73 score before batch b3", "score_full": "unreviewed A73 score",
             "score_a76b": "ablation score (amendment 76)", "score_a76a": "ablation score before batch b3", "runtime.json": "PC GPU latency benchmark",
             "agreement_75f": "labeller agreement file", "range_ttc_v13": "KITTI replay report v13", "ttc_t3_v15": "T3 report v15",
             "source_hashes": "source versions record", "Object_Report": "object detection report of the project", "Object_Review2": "second review of the object report", "kitti_replay_v1": "KITTI replay result file", "HANDOFF": "project hand-off notes"}
    for key, name in known.items():
        if key in path:
            return name
    if path.startswith("offrepo:"):
        return "project records outside the repository"
    if path.endswith(".kt"):
        return "app source code"
    if path.endswith((".py", ".sh")):
        return f"script {Path(path).name}"
    return Path(path).stem.replace("_", " ") if path else None


def source_line(text: str) -> str:
    """A 'Source:' line without its internal tags: keep the readable words; if only tags were there, name them; if nothing is there, return ''."""
    tags = SRC_TAG.findall(text)
    rest = re.sub(r"\s+", " ", SRC_TAG.sub("", text[len("Source:"):])).strip(" ;,.:")
    rest = re.sub(r"\s+([;,.])", r"\1", rest)
    if rest:
        return f"Source: {rest}."
    labels: list[str] = []
    for t in tags:
        for spec in t.split("[src:"):
            lab = _label(spec)
            if lab and lab not in labels:
                labels.append(lab)
    if not labels:
        return ""
    return "Source: " + ("; ".join(labels[:4])) + (f" ({rest})" if rest else "") + ". Details in Appendix B."


REFS: dict = {}
COVER_TITLE = "Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"


def _centered(document, text: str, size: float, bold: bool = False, font: str = "Cambria", space_after: float = 6, color=None):
    p = document.add_paragraph()
    p.alignment = 1
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    r.font.name = font
    r.font.size = Pt(size)
    r.bold = bold
    if color:
        r.font.color.rgb = RGBColor(*color)
    return p


def _field(paragraph, instruction: str, placeholder: str = "") -> None:
    """Insert a Word complex field (TOC, PAGE) into a paragraph."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    run = paragraph.add_run()
    for kind, text in (("begin", None), (None, instruction), ("separate", None), (None, placeholder), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
            run._r.append(el)
        elif text is instruction:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = f" {instruction} "
            run._r.append(it)
        else:
            t = OxmlElement("w:t")
            t.text = placeholder
            run._r.append(t)


def add_cover(document, logo: Path | None, fields: dict | None = None) -> None:
    """Cover page in the layout of the 17/11 report; the group, member, supervisor and city cells stay as <...> placeholders for the owner to fill in Word."""
    _centered(document, "MINISTRY OF EDUCATION AND TRAINING", 14, bold=True, space_after=12)
    if logo and Path(logo).is_file():
        p = document.add_paragraph()
        p.alignment = 1
        p.add_run().add_picture(str(logo), width=Cm(6))
    _centered(document, "FPT UNIVERSITY", 32, bold=True, space_after=18)
    _centered(document, "Capstone Project Document", 26, bold=True, space_after=18)
    _centered(document, COVER_TITLE, 22, bold=True, space_after=30)
    t = document.add_table(rows=5, cols=2)
    t.style = "Table Grid"
    f = fields or {}
    rows = [(("Group Name" if f.get("group") else "<Group Name>"), f.get("group", "<Group Name>")),
            ("Group Members", f.get("members", "<Member name> <RollNo> <Student code>\n<Member name> <RollNo> <Student code>\n<Member name> <RollNo> <Student code>")),
            ("Supervisor", f.get("supervisor", "<Supervisor name>")), ("Ext Supervisor", f.get("ext_supervisor", "<Ext Supervisor name, if any>")),
            ("Capstone Project code", f.get("code", "FA26AI50"))]
    for row, (a, b) in zip(t.rows, rows):
        for cell, text in zip(row.cells, (a, b)):
            cell.text = ""
            run = cell.paragraphs[0].add_run(text)
            run.font.name = "Cambria"
            run.font.size = Pt(12)
            run.bold = text in ("Group Members", "Supervisor", "Ext Supervisor", "Capstone Project code")
    _centered(document, "", 12, space_after=30)
    _centered(document, f.get("place_date", "- <City>, <month>/2026 -"), 14, space_after=0)
    document.add_page_break()
    document.core_properties.title = COVER_TITLE
    document.core_properties.subject = f"Capstone project {f.get('code', 'FA26AI50')}, AI part"


def add_toc(document) -> None:
    """Table of contents as a Word field (Word asks to update fields when the file is opened) and page numbers in the footer."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    p = document.add_paragraph()
    r = p.add_run("Table of contents")
    r.bold = True
    r.font.size = Pt(16)
    _field(document.add_paragraph(), 'TOC \\o "1-3" \\h \\z \\u', "Right-click and choose Update field to build the table of contents.")
    document.add_page_break()
    sec = document.sections[0]
    sec.different_first_page_header_footer = True            # no page number on the cover
    fp = sec.footer.paragraphs[0]
    fp.alignment = 1
    _field(fp, "PAGE", "1")
    st = document.settings.element
    uf = OxmlElement("w:updateFields")
    uf.set(qn("w:val"), "true")
    st.append(uf)


def build(args) -> None:
    global REFS
    REFS = load_refs_map()
    document = docx.Document(args.template) if Path(args.template).is_file() else docx.Document()   # clean default style when the faculty template is absent
    clear_body(document)
    if not args.no_cover:
        add_cover(document, args.logo, json.loads(Path(args.cover_json).read_text(encoding='utf-8')) if args.cover_json else None)
        add_toc(document)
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
                if text.startswith("Source:") and not args.keep_src:
                    text = source_line(text)
                    if not text:                      # nothing readable is left once the internal tags are gone
                        para_buf.clear()
                        return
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
    ap.add_argument("--out", default=str(ROOT / "FA26AI50_Thesis_AI_draft.docx"))
    ap.add_argument("--logo", type=Path, default=ROOT / "media" / "logo_fpt.png", help="logo for the cover page (skipped when missing)")
    ap.add_argument("--cover-json", default=None, help="JSON with group, members, supervisor, ext_supervisor, code, place_date for the cover page (keep it outside the repository)")
    ap.add_argument("--no-cover", action="store_true", help="omit the cover page and the table of contents")
    ap.add_argument("--keep-src", action="store_true", help="show [src: ...] tags (default: dropped, Appendix B lists the sources)")
    ap.add_argument("--show-changes", action="store_true")
    a = ap.parse_args()
    a.no_src = not a.keep_src
    build(a)
