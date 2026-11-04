import copy
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches
from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER

import lib
from lib import Writer, add_runs, field_paragraph
from refs import REFS
import content_a as A
import content_b as B
import content_c as C

lib.REFS.update(REFS)
import json
PAGES = json.load(open("pages.json")) if os.path.exists("pages.json") else {}
doc = Document("tpl.docx")
body = doc.element.body


def ptext(p):
    return "".join(t.text or "" for t in p.iter(qn("w:t"))).strip()


def is_heading(el):
    if el.tag != qn("w:p"):
        return None
    ps = el.find(qn("w:pPr") + "/" + qn("w:pStyle"))
    if ps is not None and ps.get(qn("w:val")) in ("Heading1", "Heading2", "Heading3"):
        return ps.get(qn("w:val"))
    return None


# ---------- cover ----------
t0, t1, t2, t3 = doc.tables[:4]
cell = t1.rows[2].cells[0]
for p in cell.paragraphs:
    for r in p.runs:
        if "Project name" in r.text or r.text.strip() in ("[", "]"):
            r.text = ""
    if not ptext(p._p) and p.runs:
        p.runs[0].text = A.TITLE
for row in t2.rows:
    if "Capstone Project code" in row.cells[0].text:
        c = row.cells[1]
        c.paragraphs[0].text = ""
        c.paragraphs[0].add_run("FA26AI71").bold = True

# ---------- acronym table ----------
rows = t3.rows
proto = copy.deepcopy(rows[1]._tr)
for r in list(rows)[1:]:
    t3._tbl.remove(r._tr)
for ab, de in A.ACRONYMS:
    tr = copy.deepcopy(proto)
    ts = list(tr.iter(qn("w:t")))
    ts[0].text = ab
    ts[1].text = de
    for extra in ts[2:]:
        extra.text = ""
    t3._tbl.append(tr)

# ---------- remove instruction paragraphs and methodology sample 2 ----------
els = list(body)
start_idx = next(i for i, e in enumerate(els) if is_heading(e) == "Heading1" and ptext(e).startswith("Acknowledgement")) - 1
remove = set()
in_sample2 = False
for el in els[start_idx + 1:]:
    if el.tag == qn("w:sectPr"):
        continue
    h = is_heading(el)
    txt = ptext(el) if el.tag == qn("w:p") else ""
    if h == "Heading1" and txt.startswith("IV. Methodology (sample 2)"):
        in_sample2 = True
    elif h == "Heading1" and txt.startswith("V. System Design"):
        in_sample2 = False
    if in_sample2:
        remove.add(el)
        continue
    if h == "Heading1" and txt == "IV. Methodology":
        remove.add(el)
        continue
    if el.tag == qn("w:p") and not h:
        has_break = el.find(".//" + qn("w:br")) is not None or el.find(".//" + qn("w:sectPr")) is not None
        if txt.startswith("[") or (txt == "" and not has_break and el.find(".//" + qn("w:drawing")) is None):
            remove.add(el)
for el in remove:
    body.remove(el)

# rename sample 1 heading
for el in body:
    if is_heading(el) == "Heading1" and ptext(el).startswith("IV. Methodology (sample 1)"):
        for t in el.iter(qn("w:t")):
            t.text = t.text.replace(" (sample 1)", "")

# page break before main chapters and front-matter headings
for el in body:
    if is_heading(el) == "Heading1" and ptext(el):
        from docx.text.paragraph import Paragraph
        Paragraph(el, doc._body).paragraph_format.page_break_before = True

# ---------- fill content ----------
CH = {"I.": A.ch1, "II.": A.ch2, "III.": B.ch3, "IV.": B.ch4, "V.": C.ch5, "VI.": C.ch6, "VII.": C.ch7}
heads = [(el, is_heading(el), ptext(el)) for el in list(body) if is_heading(el)]
chapter = None
list_tables_anchor = list_figs_anchor = refs_anchor = None
for el, lvl, txt in heads:
    if lvl == "Heading1":
        chapter = txt.split(" ")[0]
        par = type("P", (), {})()
        w = Writer(doc, el)
        if txt.startswith("Acknowledgement"):
            A.acknowledgement(w)
        elif txt.startswith("Definition and Acronyms"):
            Writer(doc, el).p("The following acronyms and terms are used throughout this document.")
        elif txt.startswith("List of tables"):
            list_tables_anchor = el
        elif txt.startswith("List of figures"):
            list_figs_anchor = el
        elif txt.startswith("VIII. References"):
            refs_anchor = el
        elif txt.startswith("IX. Appendices"):
            C.ch9(Writer(doc, el))
        continue
    fn = CH.get(chapter)
    if fn:
        key = re.sub(r"\s+", " ", txt).strip()
        fn(Writer(doc, el), key)

# Acknowledgement / acronyms: move acronym table directly after the intro paragraph (already in place)

# ---------- references ----------
w = Writer(doc, refs_anchor)
w.p("References are listed in IEEE style in the order in which they are first cited.", space_after=6)
for i, k in enumerate(lib.REF_ORDER, 1):
    par = w.p(f"[{i}] " + REFS[k].replace("<", "(").replace(">", ")"), align="left", space_after=3)
    par.paragraph_format.left_indent = Pt(24)
    par.paragraph_format.first_line_indent = Pt(-24)

# ---------- list of tables / figures (fields with static result) ----------
for anchor, kind in ((list_tables_anchor, "Table"), (list_figs_anchor, "Figure")):
    cp = PAGES.get("captions", {}).get(kind, []) if os.path.exists("pages.json") else []
    lines = [f"{kind} {i}: {re.sub(r'[{][^}]*[}]', '', c)}" + (f"\t{cp[i-1]}" if i - 1 < len(cp) else "") for i, c in enumerate(lib.CAPTIONS[kind], 1)]
    pars = field_paragraph(doc, f' TOC \\h \\z \\c "{kind}" ', lines)
    for p in pars:
        p.paragraph_format.tab_stops.add_tab_stop(Inches(6.27), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    a = anchor
    for p in pars:
        a.addnext(p._p)
        a = p._p

# ---------- static TOC / lists with page numbers ----------
import json
HEAD_LIST = [(is_heading(el), ptext(el)) for el in body if is_heading(el) in ("Heading1", "Heading2") and ptext(el)]
json.dump({"headings": HEAD_LIST, "captions": {k: [f"{k} {i}:" for i in range(1, len(v) + 1)] for k, v in lib.CAPTIONS.items()}},
          open("toc_items.json", "w"))
sdt = body.find(qn("w:sdt"))
content = sdt.find(qn("w:sdtContent"))
paras = content.findall(qn("w:p"))
def style_of(p):
    s = p.find(qn("w:pPr") + "/" + qn("w:pStyle"))
    return s.get(qn("w:val")) if s is not None else None
ppr = {}
for p in paras:
    st = style_of(p)
    if st in ("TOC1", "TOC2") and st not in ppr:
        ppr[st] = copy.deepcopy(p.find(qn("w:pPr")))
end_par = paras[-1]
for p in paras:
    if style_of(p) in ("TOC1", "TOC2"):
        content.remove(p)
def mk_run(text=None, tab=False, fld=None, instr=None):
    r = OxmlElement("w:r")
    if fld:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), fld); r.append(e)
    elif instr:
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = instr; r.append(e)
    elif tab:
        r.append(OxmlElement("w:tab"))
    else:
        e = OxmlElement("w:t"); e.set(qn("xml:space"), "preserve"); e.text = text; r.append(e)
    return r
hp = PAGES.get("headings", [])
for i, (lvl, txt) in enumerate(HEAD_LIST):
    p = OxmlElement("w:p")
    p.append(copy.deepcopy(ppr["TOC1" if lvl == "Heading1" else "TOC2"]))
    if i == 0:
        p.append(mk_run(fld="begin")); p.append(mk_run(instr=' TOC \\o "1-2" \\h \\z \\u ')); p.append(mk_run(fld="separate"))
    p.append(mk_run(text=txt)); p.append(mk_run(tab=True)); p.append(mk_run(text=str(hp[i]) if i < len(hp) else ""))
    end_par.addprevious(p)

# ---------- update fields on open ----------
settings = doc.settings.element
uf = OxmlElement("w:updateFields")
uf.set(qn("w:val"), "true")
anchor_el = None
for tag in ("hdrShapeDefaults", "footnotePr", "endnotePr", "compat", "docVars", "rsids"):
    anchor_el = settings.find(qn("w:" + tag))
    if anchor_el is not None:
        break
anchor_el.addprevious(uf)

out = sys.argv[1] if len(sys.argv) > 1 else "FA26AI71_Capstone_Report.docx"
doc.save(out)
print("saved", out, "tables", len(lib.CAPTIONS["Table"]), "figures", len(lib.CAPTIONS["Figure"]), "refs", len(lib.REF_ORDER))
unused = [k for k in REFS if k not in lib.REF_ORDER]
print("unused refs:", unused)
