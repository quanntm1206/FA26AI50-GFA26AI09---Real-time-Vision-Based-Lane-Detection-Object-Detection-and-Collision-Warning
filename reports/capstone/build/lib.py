"""Helpers to fill the FPT capstone template with python-docx, keeping template styles."""
import copy
import re
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

REFS = {}       # key -> IEEE string
REF_ORDER = []  # keys in order of first citation
CAPTIONS = {"Table": [], "Figure": []}


def cite(m):
    keys = [k.strip() for k in m.group(1).split(",")]
    nums = []
    for k in keys:
        if k not in REFS:
            raise KeyError(f"unknown ref {k}")
        if k not in REF_ORDER:
            REF_ORDER.append(k)
        nums.append(REF_ORDER.index(k) + 1)
    return "[" + "], [".join(str(n) for n in nums) + "]"


TOKEN = re.compile(r"(\*\*.+?\*\*|\[CONFIRM[^\]]*\]|<[A-Za-z][^<>]{0,60}>|`[^`]+`)")


def add_runs(par, text, size=None, bold=False, italic=False):
    text = re.sub(r"\{ref:([^}]+)\}", cite, text)
    for part in TOKEN.split(text):
        if not part:
            continue
        b, hl, mono = bold, False, False
        if part.startswith("**") and part.endswith("**"):
            part, b = part[2:-2], True
        elif part.startswith("[CONFIRM") or (part.startswith("<") and part.endswith(">")):
            hl = True
        elif part.startswith("`") and part.endswith("`"):
            part, mono = part[1:-1], True
        r = par.add_run(part)
        r.bold = b or None
        r.italic = italic or None
        if size:
            r.font.size = Pt(size)
        if hl:
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        if mono:
            r.font.name = "Consolas"
            r.font.size = Pt(size or 9.5)
    return par


class Writer:
    def __init__(self, doc, anchor):
        self.doc = doc
        self.anchor = anchor  # paragraph or table element after which to insert

    def _place(self, el):
        self.anchor.addnext(el)
        self.anchor = el

    def p(self, text, style="Normal", align="justify", space_after=6, size=None, bold=False, italic=False, indent=None):
        par = self.doc.add_paragraph(style=style)
        add_runs(par, text, size=size, bold=bold, italic=italic)
        pf = par.paragraph_format
        pf.space_after = Pt(space_after)
        if align == "justify":
            par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif align == "center":
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if indent:
            pf.left_indent = Inches(indent)
        self._place(par._p)
        return par

    def h(self, text, level):
        par = self.doc.add_paragraph(style=f"Heading {level}")
        add_runs(par, text)
        par.paragraph_format.space_before = Pt(10)
        par.paragraph_format.space_after = Pt(4)
        self._place(par._p)
        return par

    def bullets(self, items, num_id=1):
        for it in items:
            par = self.doc.add_paragraph(style="List Paragraph")
            add_runs(par, it)
            par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            par.paragraph_format.space_after = Pt(2)
            numPr = par._p.get_or_add_pPr().get_or_add_numPr()
            numPr.get_or_add_ilvl().val = 0
            numPr.get_or_add_numId().val = num_id
            self._place(par._p)
        self.p("", space_after=2)

    def caption(self, kind, text):
        n = len(CAPTIONS[kind]) + 1
        CAPTIONS[kind].append(text)
        par = self.doc.add_paragraph(style="Normal")
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_after = Pt(8)
        if kind == "Table":
            par.paragraph_format.keep_with_next = True
        r = par.add_run(f"{kind} ")
        r.bold = True; r.italic = True; r.font.size = Pt(10)
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), f" SEQ {kind} \\* ARABIC ")
        rr = OxmlElement("w:r")
        rpr = OxmlElement("w:rPr")
        for tag in ("w:b", "w:i"):
            rpr.append(OxmlElement(tag))
        sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "20"); rpr.append(sz)
        rr.append(rpr)
        t = OxmlElement("w:t"); t.text = str(n); rr.append(t)
        fld.append(rr)
        par._p.append(fld)
        r2 = par.add_run(": ")
        r2.bold = True; r2.italic = True; r2.font.size = Pt(10)
        add_runs(par, text, size=10, italic=True)
        self._place(par._p)
        return n

    def table(self, header, rows, caption=None, widths=None, size=9):
        if caption:
            self.caption("Table", caption)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = next(st for st in self.doc.styles if st.style_id == "Kiu2")
        t.alignment = 1
        for ci, htxt in enumerate(header):
            c = t.rows[0].cells[ci]
            c.text = ""
            add_runs(c.paragraphs[0], htxt, size=size, bold=True)
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            tcPr = c._tc.get_or_add_tcPr()
            shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "D9E2F3")
            tcPr.append(shd)
        # repeat header row
        trPr = t.rows[0]._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader"); trPr.append(th)
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                c = t.rows[ri + 1].cells[ci]
                c.text = ""
                add_runs(c.paragraphs[0], str(val), size=size)
        if widths:
            tot = sum(widths)
            for ci, w in enumerate(widths):
                for r in t.rows:
                    r.cells[ci].width = Inches(6.2 * w / tot)
        for r in t.rows:
            for c in r.cells:
                for run in c._tc.iter(qn("w:r")):
                    rpr = run.find(qn("w:rPr"))
                    if rpr is None:
                        rpr = OxmlElement("w:rPr"); run.insert(0, rpr)
                    if rpr.find(qn("w:rFonts")) is None:
                        f = OxmlElement("w:rFonts")
                        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme"):
                            f.set(qn(a), "minorHAnsi")
                        rpr.insert(0, f)
                for par in c.paragraphs:
                    par.paragraph_format.space_after = Pt(1)
                    par.paragraph_format.space_before = Pt(1)
        self._place(t._tbl)
        self.p("", space_after=4)
        return t

    def figure(self, path, caption, width=6.0):
        par = self.doc.add_paragraph(style="Normal")
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.keep_with_next = True
        par.paragraph_format.space_after = Pt(2)
        par.add_run().add_picture(path, width=Inches(width))
        self._place(par._p)
        self.caption("Figure", caption)


def field_paragraph(doc, instr, result_lines):
    """Build a complex-field paragraph list (TOC-like) with static result lines."""
    pars = []
    for i, line in enumerate(result_lines or ["Right-click and choose Update Field."]):
        par = doc.add_paragraph(style="Normal")
        par.paragraph_format.space_after = Pt(2)
        if i == 0:
            r = OxmlElement("w:r"); fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "begin"); r.append(fc); par._p.append(r)
            r = OxmlElement("w:r"); it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr; r.append(it); par._p.append(r)
            r = OxmlElement("w:r"); fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "separate"); r.append(fc); par._p.append(r)
        par.add_run(line)
        if i == len(result_lines or [1]) - 1:
            r = OxmlElement("w:r"); fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "end"); r.append(fc); par._p.append(r)
        pars.append(par)
    return pars
