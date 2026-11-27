"""Build the defence deck (AI part) on the FPT Capstone Defense template from the thesis sources and slides_ai_content.md.

  python scripts/build_slides_pptx.py --template <FPT_Capstone_Defense_Template.pptx> --out <deck.pptx> [--clips <dir of blurred clips>] [--team-json <file>]

The template supplies the look (title and nav chrome, colours, cards). Section, title, team and closing slides are edited in place; all other
slides are drawn with template-style shapes on the "FPT Content" layout, with the nav copied from a template slide of the same section.
Speaker notes (Vietnamese) come from docs/reports/final/slides/slides_ai_content.md. Numbers in tables are parsed from the thesis markdown.
Clips are embedded only when the blurred file exists in --clips; otherwise a labelled placeholder box is drawn.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
DR = ROOT / "docs/reports/final/capstone_drafts"
SL = ROOT / "docs/reports/final/slides"

DARK, GREY, LIGHT, ORANGE, PEACH, BLUE, GREEN, LINE, DKORANGE, WHITE = "1F2A37", "5B6573", "F5F6F8", "F27024", "FDEBDD", "0A6BB8", "1DAF4B", "E3E6EA", "C2500F", "FFFFFF"
X0, W, Y0, Y1 = 3.45, 9.40, 1.45, 6.62
NAV_REF = {0: 5, 1: 10, 2: 12, 3: 17, 4: 20, 5: 26}     # template slide (1-based) whose nav chrome is copied, per section
CITES: dict[int, int] = {}      # thesis reference number -> number on the slides, in order of first citation


def cite(n: int) -> int:
    return CITES.setdefault(n, len(CITES) + 1)


def fm(s: str) -> str:
    return re.sub(r"\{(\d+)\}", lambda m: str(cite(int(m.group(1)))), s)


TITLE = "Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"

# ------------------------------------------------------------------ markdown sources
def read(p: Path) -> str:
    return open(p, encoding="utf-8").read().replace("\r\n", "\n")


def clean(s: str) -> str:
    s = s.replace("`", "")
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    return s.strip()


def parse_md() -> list[dict]:
    t = read(SL / "slides_ai_content.md")
    out = []
    for m in re.finditer(r"^## (.+?)\n(.*?)(?=^## |^# |\Z)", t, flags=re.S | re.M):
        head, body = m.group(1), m.group(2)
        d = {"head": head, "on": [], "notes": "", "ask": "", "visual": "", "table": []}
        mode = "on" if re.match(r"B\d+\.", head) else None
        for ln in body.split("\n"):
            if ln.startswith("**On slide:**"):
                mode = "on"
                rest = ln[len("**On slide:**"):].strip()
                if rest:
                    d["on"].append(rest)
            elif ln.startswith("**Visual:**"):
                mode = None
                d["visual"] = clean(ln[len("**Visual:**"):])
            elif ln.startswith("**Notes (VN):**"):
                mode = None
                d["notes"] = ln[len("**Notes (VN):**"):].strip()
            elif ln.startswith("**If asked:**"):
                mode = None
                d["ask"] = ln[len("**If asked:**"):].strip()
            elif mode == "on" and ln.startswith("- "):
                d["on"].append(clean(ln[2:]))
            elif mode == "on" and ln.startswith("|"):
                d["table"].append([c.strip() for c in ln.strip().strip("|").split("|")])
        out.append(d)
    return out


MD = parse_md()


def blk(sub: str) -> dict:
    for d in MD:
        if sub.lower() in d["head"].lower():
            return d
    raise KeyError(sub)


def note_text(*subs: str) -> str:
    parts = []
    for s in subs:
        d = blk(s)
        parts.append(d["notes"] + (f"\n\nNếu bị hỏi: {d['ask']}" if d["ask"] else ""))
    return "\n\n".join(parts)


def md_table(path: Path, caption_start: str) -> list[list[str]]:
    lines = read(path).split("\n")
    i = next(n for n, l in enumerate(lines) if l.replace("**", "").startswith(caption_start))
    while not lines[i].startswith("|"):
        i += 1
    rows = []
    while i < len(lines) and lines[i].startswith("|"):
        if not set(lines[i].replace("|", "").strip()) <= set("-: "):
            rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
        i += 1
    return rows


# ------------------------------------------------------------------ pptx primitives
def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def para_fmt(p, size, color=DARK, bold=False, bullet=False, align=None, after=4, italic=False):
    p.space_after = Pt(after)
    if align:
        p.alignment = align
    for r in p.runs:
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = rgb(color)
    if bullet:
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.22))))
        pPr.set("indent", str(-int(Inches(0.22))))
        bu = etree.SubElement(pPr, qn("a:buChar"))
        bu.set("char", "•")


def add_text(slide, x, y, w, h, paras, size=16, color=DARK, bold=False, bullet=False, align=None, anchor=MSO_ANCHOR.TOP, after=4):
    """paras: list of str | (str, {size,color,bold,bullet,italic})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    first = True
    for item in paras:
        txt, o = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.add_run().text = txt
        para_fmt(p, o.get("size", size), o.get("color", color), o.get("bold", bold), o.get("bullet", bullet), o.get("align", align), o.get("after", after), o.get("italic", False))
    return tb


def rect(slide, x, y, w, h, fill=WHITE, line=LINE, radius=0.06, dash=False):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = radius
    s.shadow.inherit = False
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1)
        if dash:
            s.line.dash_style = MSO_LINE.DASH
    else:
        s.line.fill.background()
    return s


def chip(slide, x, y, w, text, h=0.36, size=13):
    rect(slide, x, y, w, h, fill=PEACH, line=None, radius=0.12)
    add_text(slide, x + 0.08, y, w - 0.1, h, [text], size=size, color=DKORANGE, bold=True, anchor=MSO_ANCHOR.MIDDLE)


def strip(slide, x, y, w, h, label, text, size=14):
    rect(slide, x, y, w, h, fill=PEACH, line=None)
    tb = slide.shapes.add_textbox(Inches(x + 0.15), Inches(y), Inches(w - 0.3), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    r0 = p.add_run()
    r0.text = label + "  "
    r0.font.size = Pt(size)
    r0.font.bold = True
    r0.font.color.rgb = rgb(DKORANGE)
    r1 = p.add_run()
    r1.text = text
    r1.font.size = Pt(size)
    r1.font.color.rgb = rgb(DARK)


def kpi(slide, x, y, w, h, big, small):
    rect(slide, x, y, w, h, fill=PEACH, line=None)
    add_text(slide, x, y + 0.08, w, h * 0.55, [big], size=28 if len(big) <= 11 else 20, color=ORANGE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, x + 0.1, y + h * 0.58, w - 0.2, h * 0.38, [small], size=12, color=GREY, align=PP_ALIGN.CENTER)


def pic(slide, path, x, y, w, h):
    path = Path(path)
    if not path.is_file():
        add_text(slide, x, y, w, h, [f"[missing figure: {path.name}]"], size=12, color=GREY)
        return
    im = Image.open(path)
    iw, ih = im.size
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def table(slide, x, y, colw, rows, size=11, row_h=0.32, hl_last=False, colors=None, bold_first=False):
    nr, nc = len(rows), len(rows[0])
    gf = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(colw)), Inches(row_h * nr))
    tbl = gf.table
    tbl.horz_banding = False
    tbl.first_row = True
    for j, cw in enumerate(colw):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.025)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.add_run().text = clean(val)
            hdr = i == 0
            last = hl_last and i == nr - 1
            col = WHITE if hdr else DARK
            if colors and not hdr and (i, j) in colors:
                col = colors[(i, j)]
            para_fmt(p, size, col, bold=hdr or last or (bold_first and j == 0), after=0, align=PP_ALIGN.CENTER if hdr and j > 0 else None)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(ORANGE if hdr else (PEACH if last else (WHITE if i % 2 else LIGHT)))
    return gf


def set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def drop(shape):
    shape._element.getparent().remove(shape._element)


def set_para_text(p, text):
    runs = p.runs
    if runs:
        runs[0].text = text
        for r in runs[1:]:
            r._r.getparent().remove(r._r)
    else:
        p.add_run().text = text


def set_lines(shape, lines):
    ps = shape.text_frame.paragraphs
    for i, l in enumerate(lines):
        if i < len(ps):
            set_para_text(ps[i], l)
    for p in ps[len(lines):]:
        p._p.getparent().remove(p._p)


def set_value(shape, value, para=0):
    p = shape.text_frame.paragraphs[para]
    rs = p.runs
    rs[1].text = value
    for r in rs[2:]:
        r._r.getparent().remove(r._r)


def by_id(slide, sid):
    return next(s for s in slide.shapes if s.shape_id == sid)


# ------------------------------------------------------------------ deck object
class Deck:
    def __init__(self, template: Path, clips: Path | None, team: dict):
        self.prs = Presentation(str(template))
        self.tpl = list(self.prs.slides)            # template slides, 0-based
        self.layout = self.prs.slide_layouts.get_by_name("FPT Content")
        self.order: list = []
        self.clips = clips
        self.team = team

    def keep(self, tpl_index: int):
        s = self.tpl[tpl_index - 1]
        self.order.append(s)
        return s

    def content(self, section: int, title: str, notes: str = ""):
        s = self.prs.slides.add_slide(self.layout)
        for sh in list(s.shapes):
            drop(sh)
        ref = self.tpl[NAV_REF[section] - 1]
        for sh in ref.shapes:
            if sh.name.startswith("nav") or sh.is_placeholder:
                s.shapes._spTree.append(copy.deepcopy(sh._element))
        for sh in s.shapes:
            if sh.is_placeholder and sh.has_text_frame and sh.text_frame.text.strip() and sh.name == "Text 4":
                set_para_text(sh.text_frame.paragraphs[0], title)
        if notes:
            set_notes(s, notes)
        self.order.append(s)
        return s

    def video(self, slide, name, x, y, w, h, caption=""):
        p = (self.clips / name) if self.clips else None
        if p and p.is_file():
            poster = p.with_suffix(".poster.png")
            if not poster.is_file():
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-frames:v", "1", str(poster)], check=True)
            im = Image.open(poster)
            sc = min(w / im.size[0], h / im.size[1])
            vw, vh = im.size[0] * sc, im.size[1] * sc
            slide.shapes.add_movie(str(p), Inches(x + (w - vw) / 2), Inches(y + (h - vh) / 2), Inches(vw), Inches(vh), poster_frame_image=str(poster), mime_type="video/mp4")
        else:
            rect(slide, x, y, w, h, fill=LIGHT, line=GREY, dash=True)
            add_text(slide, x, y, w, h, [("Clip placeholder", {"bold": True, "color": GREY}), (name, {"size": 12, "color": GREY}), ("(blurred clip not embedded yet)", {"size": 11, "color": GREY})],
                     size=14, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        if caption:
            add_text(slide, x, y + h + 0.02, w, 0.3, [caption], size=11, color=GREY, align=PP_ALIGN.CENTER)

    def finish(self, out: Path):
        sldIdLst = self.prs.slides._sldIdLst
        ids = {sl.slide_id: el for el, sl in zip(list(sldIdLst), list(self.prs.slides))}
        keep_ids = [sl.slide_id for sl in self.order]
        for el in list(sldIdLst):
            sldIdLst.remove(el)
        for sid in keep_ids:
            sldIdLst.append(ids[sid])
        for sid, el in ids.items():
            if sid not in keep_ids:
                self.prs.part.drop_rel(el.get(qn("r:id")))
        self.prs.save(str(out))


def autosize(items: list[str], narrow: bool = False) -> float:
    n = sum(len(i) for i in items)
    if narrow:
        return 16 if n < 500 else 14 if n < 750 else 12.5 if n < 1000 else 11
    return 20 if n < 600 else 18 if n < 900 else 16 if n < 1300 else 14


def bullets_slide(d: Deck, sec: int, title: str, bullets: list[str], notes: str, figure: str | None = None, fig_w=4.6, strip_txt: tuple | None = None):
    s = d.content(sec, title, notes)
    top = Y0
    bottom = Y1 - (0.95 if strip_txt else 0)
    if figure and Path(DR / figure).is_file():
        im = Image.open(DR / figure)
        asp = im.size[0] / im.size[1]
        if asp > 1.9:           # wide figure: on top
            pic(s, DR / figure, X0, top, W, 2.5)
            top += 2.6
            add_text(s, X0, top, W, bottom - top, bullets, size=min(autosize(bullets), 16), bullet=True)
        else:
            add_text(s, X0, top, W - fig_w - 0.2, bottom - top, bullets, size=autosize(bullets, narrow=True), bullet=True)
            pic(s, DR / figure, X0 + W - fig_w, top, fig_w, bottom - top)
    else:
        add_text(s, X0, top, W, bottom - top, bullets, size=autosize(bullets), bullet=True, after=8)
    if strip_txt:
        strip(s, X0, Y1 - 0.85, W, 0.85, strip_txt[0], strip_txt[1], size=13)
    return s


def md_slide(d: Deck, sec: int, title: str, key: str, figure: str | None = None, fig_w=4.6, strip_txt=None, extra_notes: str = ""):
    b = blk(key)
    return bullets_slide(d, sec, title, b["on"], note_text(key) + extra_notes, figure, fig_w, strip_txt)


def parse_visual_png(visual: str) -> str | None:
    m = re.search(r"(charts/[\w.]+\.png|media/[\w.]+\.jpg)", visual)
    return m.group(1) if m else None


def build(args) -> None:
    team = json.loads(Path(args.team_json).read_text(encoding="utf-8")) if args.team_json else {}
    d = Deck(Path(args.template), Path(args.clips) if args.clips else None, team)
    T = lambda k, default: team.get(k, default)

    # ---------------- 1 title
    s = d.keep(1)
    set_lines(by_id(s, 4), [T("program", "<Program / Major>") + "  -  Capstone Project Defense"])
    t = by_id(s, 5)
    set_lines(t, [TITLE])
    for r in t.text_frame.paragraphs[0].runs:
        r.font.size = Pt(26)
    set_value(by_id(s, 7), T("presented", "Nguyen Tran Minh Quan - SE194342, Do Khang - <ID>, Triet - <ID>"))
    set_value(by_id(s, 9), T("supervisor", "Nguyễn Xuân Huy, <Department>; external: Nguyễn Quốc Trung"))
    set_value(by_id(s, 11), T("group", "FA26AI50_GFA26AI09  -  <Semester>"))
    set_value(by_id(s, 13), T("date", "<DD/MM/YYYY>"))
    set_notes(s, "Chào hội đồng. Phần AI của nhóm xây dựng và đánh giá một hệ cảnh báo va chạm phía trước chỉ dùng một camera điện thoại. Điểm khác với nhiều đề tài là nhóm đo cả cảnh báo đúng lẫn cảnh báo sai, và báo cáo cả những gì không hiệu quả.\n\nNếu bị hỏi: phạm vi chỉ phần AI (perception, warning logic, evaluation, on-device deployment), không gồm giao diện hay service (§1.6).")

    # ---------------- 2 outline
    s = d.keep(2)
    sub = ["Problem, research questions, scope", "Lane, detection, range, TTC, open-source systems", "Pipeline, protocol, data, ethics", "Setup, metrics and protocol", "RQ1 to RQ4, comparison, qualitative, ablation, demo", "Discussion, limitations register, future work"]
    for sid, line in zip((8, 11, 14, 17, 20, 23), sub):
        sh = by_id(s, sid)
        ps = sh.text_frame.paragraphs
        set_para_text(ps[1], line)
    set_notes(s, "Sáu phần theo khung của trường. Điểm nhấn của nhóm: phần Kết quả theo bốn câu hỏi nghiên cứu, và phần Kết luận có sổ hạn chế riêng cho khả năng đánh giá. Khoảng một phút.")

    # ---------------- 3 team
    s = d.keep(3)
    cards = [("Nguyen Tran Minh Quan", "SE194342", "Team leader", "<Owned module / task>"),
             ("Do Khang", "<Student ID>", "<Role>", "<Owned module / task>"),
             ("Triet <full name>", "<Student ID>", "<Role>", "<Owned module / task>")]
    team_cards = T("cards", cards)
    base = (20, 28, 36)
    for k, (nm, sid, role, mod) in enumerate(team_cards):
        set_lines(by_id(s, base[k]), [nm])
        for r in by_id(s, base[k]).text_frame.paragraphs[0].runs:
            r.font.size = Pt(12)
        set_lines(by_id(s, base[k] + 1), [sid])
        set_lines(by_id(s, base[k] + 3), [role])
        set_lines(by_id(s, base[k] + 4), [mod])
    for sh in list(s.shapes):
        if 41 <= sh.shape_id <= 48:
            drop(sh)
    for sh in s.shapes:
        if 17 <= sh.shape_id <= 40:
            sh.left = sh.left + Inches(1.2)
    sup = by_id(s, 51)
    set_value(sup, T("sup_line", "Nguyễn Xuân Huy  -  <Department, FPT University>; external supervisor: Nguyễn Quốc Trung"), 0)
    set_value(sup, T("collab", "<tools and rhythm used by the team>"), 1)
    set_notes(s, "Giới thiệu từng thành viên và phần mình phụ trách. (Điền vai trò và module cụ thể của Khang và Triết trước buổi bảo vệ.)")

    # ================= 01 Introduction
    s = d.keep(4)
    set_lines(by_id(s, 4), ["Why single-camera FCW and false warnings", "Research questions and the research gap", "Objectives, scope and contributions"])
    set_notes(s, "Phần 1: giới thiệu. Nói ngắn bài toán, bốn câu hỏi nghiên cứu và phạm vi.")

    s = d.content(0, "Background & Motivation", note_text("A warning that is often false", "Why it is hard"))
    chip(s, X0, 1.45, 2.3, "Context")
    add_text(s, X0, 1.9, 4.6, 1.2, ["A forward collision warning (FCW) on one phone camera needs no radar and runs on the device; it is judged by false warnings as much as by hits."], size=14)
    chip(s, X0, 3.2, 2.3, "Motivation")
    add_text(s, X0, 3.65, 4.6, 1.25, ["Drivers who meet false alarms learn to ignore the system, so quality is a pair: right and in-time warnings, and wrong ones. We count both (IVBSS valid-warning definition [%d]; false alarms [%d])." % (cite(2), cite(1))], size=14)
    chip(s, X0, 4.95, 2.3, "Key figure")
    add_text(s, X0, 5.4, 4.6, 1.2, [("26.9 false level-1 warnings per hour", {"bold": True, "color": ORANGE, "size": 18}), ("on our test drive, against a registered target of at most 1 per hour (Section 4.5)", {"size": 13, "color": GREY})])
    pic(s, DR / "charts/fig_teaser.png", X0 + 4.9, 1.45, 4.5, 4.9)
    add_text(s, X0 + 4.9, 6.35, 4.5, 0.3, ["Concept sketch, not measured data"], size=11, color=GREY, align=PP_ALIGN.CENTER)

    s = d.content(0, "Problem Statement & Research Gap", note_text("Four research questions", "Why it is hard"))
    cw = 2.95
    for k, (ttl, items) in enumerate([
            ("Why it is hard", ["One camera gives no direct range", "Which vehicle is the lead?", "A phone is a constrained computer", "Almost no ground truth on real roads"]),
            ("Research gap", ["Literature reports component metrics on other roads", "Open-source projects publish no false-warning rate on a common drive set", "Nobody reports false warnings per hour for a phone-only pipeline (we found none)"]),
            ("Research questions", ["RQ1: which signals reduce false warnings without losing real threats?", "RQ2: where does the warning rule lose time?", "RQ3: how does it compare with open-source systems?", "RQ4: does it run in real time on a mid-range phone?"])]):
        x = X0 + k * (cw + 0.275)
        rect(s, x, 1.45, cw, 4.0)
        add_text(s, x + 0.12, 1.55, cw - 0.24, 0.4, [ttl], size=16, bold=True)
        add_text(s, x + 0.12, 2.05, cw - 0.24, 3.35, items, size=13 if k != 2 else 12.5, bullet=True, after=6)
    strip(s, X0, 5.65, W, 0.95, "Problem statement:", "Given one phone camera, the system must warn of a lead vehicle in time while keeping false warnings low; we measure both under one self-registered protocol and report what does not work.", size=13)

    s = d.content(0, "Project Objectives", note_text("Four research questions"))
    rows = [("01", "General objective", "Build a single-camera FCW pipeline on a mid-range phone and evaluate its warning quality (right and wrong warnings) under a self-registered protocol."),
            ("02", "Specific objectives", "O1: measure the pipeline and its deployment on the phone.  O2: diagnose false warnings and test candidate fixes.  O3: compare with open-source systems under one protocol.  O4: state the limits of the evidence."),
            ("03", "Expected outcomes", "A phone prototype with a measured deployment, a record of 76 amendments (mostly negative results), a same-protocol comparison, and an explicit list of limitations.")]
    for k, (n, h, txt) in enumerate(rows):
        y = 1.45 + k * 1.7
        rect(s, X0, y, W, 1.55)
        add_text(s, X0 + 0.1, y + 0.3, 0.9, 0.8, [n], size=30, color=ORANGE, bold=True, align=PP_ALIGN.CENTER)
        add_text(s, X0 + 1.1, y + 0.1, W - 1.3, 0.4, [h], size=16, bold=True)
        add_text(s, X0 + 1.1, y + 0.55, W - 1.3, 0.95, [txt], size=14)

    s = d.content(0, "Scope & Contributions", note_text("Four research questions", "Future work and what we do not claim"))
    rect(s, X0, 1.45, 4.55, 5.1)
    add_text(s, X0 + 0.15, 1.55, 4.3, 0.4, ["01  Scope"], size=16, bold=True, color=ORANGE)
    add_text(s, X0 + 0.15, 2.0, 4.3, 4.4, [("In scope", {"bold": True}), ("perception, warning logic, evaluation, on-device deployment", {"bullet": True}), ("one phone (Galaxy A73), daytime, Ho Chi Minh City drive of 4.31 h", {"bullet": True}),
                                             ("Out of scope", {"bold": True}), ("user interface, packaging, service engineering", {"bullet": True}), ("safety claims; imminent-collision warning on real roads; other cities and drivers", {"bullet": True})], size=16, after=8)
    rect(s, X0 + 4.85, 1.45, 4.55, 5.1)
    add_text(s, X0 + 5.0, 1.55, 4.3, 0.4, ["02  Contributions"], size=16, bold=True, color=ORANGE)
    add_text(s, X0 + 5.0, 2.0, 4.3, 4.4, ["C1: an end-to-end phone pipeline with a measured deployment", "C2: a root-cause analysis and a self-registered record of 76 amendments", "C3: one positive result, the map gate S12, reported as a hypothesis for a new drive", "C4: a same-protocol comparison and a one-factor ablation"], size=16, bullet=True, after=10)

    # ================= 02 Related work
    s = d.keep(9)
    set_lines(by_id(s, 4), ["Lane, detection and tracking, monocular range and TTC", "Open-source projects and the research gap"])
    set_notes(s, "Phần 2: các công trình liên quan và khoảng trống nghiên cứu.")

    LIT_NOTES = "Bảng tóm tắt các công trình liên quan theo từng nhóm; mô tả và con số lấy từ chương 2 của báo cáo. [n] là số trong slide References (đánh số theo thứ tự trích trong deck). Nhóm này đọc các công trình để chọn thiết kế, không tuyên bố tái hiện toàn bộ."
    hdr = ["Study", "Approach", "Published result / figure", "Role in this work"]

    def lit_slide(title, rows, gap=None):
        s = d.content(1, title, LIT_NOTES)
        table(s, X0, 1.45, [2.1, 3.0, 2.2, 2.1], [hdr] + [[fm(c) for c in r] for r in rows], size=10, row_h=0.52, hl_last=rows[-1][0] == "This project")
        if gap:
            strip(s, X0, 6.0, W, 0.6, gap[0], fm(gap[1]), size=12.5)
        return s

    lit_slide("Literature Review (1/4): Lane Detection", [
        ["SCNN [{3}]", "segmentation; passes information along rows and columns", "introduced CULane (133,235 images)", "benchmark of our lane results"],
        ["RESA [{4}]", "segmentation with row and column information passing", "-", "follows thin structures"],
        ["UFLD [{5}]", "row-anchor; built for speed", "68.40 F1 (R18, CULane)", "reproduced: 69.44 ± 0.10"],
        ["UFLDv2 [{6}]", "row-anchor with hybrid anchors and ordinal classification", "-", "design of the phone lane student (800×320)"],
        ["LaneATT [{7}]", "anchor-based; attention between anchors", "75.09 F1 (R18)", "reproduced: 74.95 ± 0.39"],
        ["CLRNet [{8}]", "anchor-based; refines priors across feature levels, line-IoU loss", "79.58 F1 (R18)", "teacher of the phone student; reproduced 79.14 ± 0.23"],
        ["LSTR [{9}]", "predicts curve coefficients with a transformer", "-", "related work only"]],
        ("Gap:", "all of them output geometry only; none says whether a line is solid or dashed, and CULane and BDD100K [{10}] contain no Vietnamese roads."))

    lit_slide("Literature Review (2/4): Detection, Tracking and Range", [
        ["YOLOv8 / YOLO11 [{12}]", "one-stage detector, box + distribution focal loss, trained on COCO [{11}]", "our detectors scored 10 to 13 points lower on BDD100K than on COCO", "D-d is a YOLO11n network"],
        ["YOLOv10 [{13}]", "removes non-maximum suppression by dual assignment", "-", "compared in Appendix C"],
        ["SORT [{19}]", "Kalman prediction matched to boxes by IoU", "-", "the phone tracker is a simple IoU tracker"],
        ["ByteTrack [{20}]", "also associates low-score detections", "7.2 ms per frame (laptop CPU)", "PC pipeline tracker"],
        ["BoT-SORT [{21}]", "adds camera-motion compensation", "IDF1 0.7117; 22.1 ms per frame", "passed its tracking gate on KITTI"],
        ["Hoiem et al. [{23}]", "object heights and image positions constrain the viewpoint", "-", "idea behind our horizon estimate"],
        ["DisNet [{24}], DistFormer [{25}]", "learned per-object range from box size / transformer", "-", "DisNet is rung B2 of our ladder"],
        ["Depth Anything V2 [{26}], Metric3D [{27}]", "dense depth per pixel", "-", "not used: we keep a geometric model with few parameters"]])

    lit_slide("Literature Review (3/4): TTC and Standards", [
        ["Dagan et al. [{29}]", "TTC from the growth of the lead's image; the unknown height cancels", "-", "basis of the NAIVE baseline"],
        ["Kılıçarslan & Zheng [{30}]", "expansion rate is noisy and needs temporal filtering", "-", "supports filtering the TTC"],
        ["Stein et al. [{22}]", "accuracy limits of single-camera range and range rate", "-", "abstract only read; no numbers quoted"],
        ["Lee [{37}]", "optical-expansion account of braking control", "-", "origin of TTC-based thresholds"],
        ["ISO 15623 [{31}]", "TTC under constant relative velocity; nuisance-warning requirements", "-", "definition of TTC"],
        ["CAMP report [{32}]", "thresholds derived from inverse TTC", "-", "tested as a candidate (amendment 67)"],
        ["NHTSA NCAP [{33}]", "alert at TTC of at least 2.1 s (stopped), 2.0 s (slower), 2.4 s (decelerating lead)", "-", "NCAP-style scenarios (RQ2)"],
        ["Euro NCAP VRU [{34}]", "FCW before a TTC of 1.7 s", "-", "our app warns at 2.7 s"]])

    lit_slide("Literature Review (4/4): Human Factors, Open Source", [
        ["Parasuraman et al. [{1}]", "alarm effectiveness in driver-centred collision warning", "-", "false alarms lead drivers to ignore the system"],
        ["Breznitz [{35}]; Bliss & Acton [{36}]", "false alarms; collision alarms of low reliability", "-", "same reading"],
        ["IVBSS field trial [{2}]", "integrated vehicle-based safety systems", "about 0.07 false alerts per hour", "context only; source of the valid / invalid definition"],
        ["openpilot [{58}], flowpilot [{59}]", "learned driving model; phone port derived from it", "no false-warning rate published", "tier B comparators"],
        ["open-adas [{60}]", "danger-zone rule only; weights unavailable", "-", "runs on our detector"],
        ["Lyne-ADAS, Vehicle-CV-ADAS", "own FCW rules (ground-plane range; COCO detector)", "behaviour only", "tier A and B comparators"],
        ["This project", "phone pipeline + self-registered protocol", "false warnings per hour with valid-warning labels", "fills the gap"]],
        ("Research gap:", "nobody reports false warnings per hour for a phone-only pipeline (we found none; not a systematic search)."))

    # ================= 03 Methodology
    s = d.keep(11)
    set_lines(by_id(s, 4), ["System architecture on the phone", "Self-registered protocol and workflow", "Data, labels and ethics"])
    set_notes(s, "Phần 3: phương pháp. Pipeline, giao thức đánh giá và dữ liệu.")

    s = d.content(2, "System Architecture", note_text("The pipeline on the phone"))
    pic(s, DR / "charts/fig_d1_pipeline.png", X0, 1.45, 5.7, 5.1)
    for k, (h, txt) in enumerate([("Detector D-d (GPU)", fm("YOLO11n [{12}], LiteRT fp16, 544×960; vehicles and riders")), ("Lane student (HTP)", fm("UFLDv2 [{6}] distilled from CLRNet [{8}]; QDQ 16-bit activations, ego-lane polygon")),
                                  ("Warning chain", "v2m range, ekf_h TTC, on40 gate, geo_hold lead, map gate S12; level 1 at TTC ≤ 2.7 s, level 2 (audible) at ≤ 1.5 s")]):
        y = 1.45 + k * 1.72
        rect(s, X0 + 5.9, y, 3.5, 1.58)
        add_text(s, X0 + 6.0, y + 0.05, 3.3, 0.4, [h], size=14, bold=True)
        add_text(s, X0 + 6.0, y + 0.5, 3.3, 1.05, [txt], size=11.5, color=GREY)

    s = d.content(2, "Research Method", note_text("How the evidence was produced"))
    for k, (n, h, txt) in enumerate([("01", "Registration", "Candidate, data, metric, gate and decision rule written in a version-controlled file before scoring; post-hoc steps flagged."),
                                    ("02", "Labelling", "Each warning onset labelled valid or invalid on the forward video (IVBSS); owner is the final labeller."),
                                    ("03", "Selection", "Leave-one-segment-out (LOSO) against tuning on test segments; paired segment bootstrap (10,000 resamples)."),
                                    ("04", "Device test", "A-B-B-A runs on the phone; closed-loop simulation in CARLA under the same rules.")]):
        x = X0 + (k % 2) * 4.75
        y = 1.45 + (k // 2) * 2.6
        rect(s, x, y, 4.65, 2.45)
        add_text(s, x + 0.12, y + 0.1, 0.9, 0.6, [n], size=26, color=ORANGE, bold=True)
        add_text(s, x + 1.0, y + 0.18, 3.5, 0.4, [h], size=16, bold=True)
        add_text(s, x + 0.15, y + 0.85, 4.35, 1.55, [txt], size=13)

    s = d.content(2, "Research Workflow", note_text("How the evidence was produced"))
    pic(s, DR / "charts/fig_d4_protocol.png", X0, 1.45, W, 4.4)
    strip(s, X0, 5.95, W, 0.65, "Reading:", "registered gates, LOSO selection, on-device test, then a decision; negative results are kept.", size=13)

    s = d.content(2, "Data Collection & Preparation", note_text("Data: one drive, one phone"))
    pic(s, DR / "charts/fig_d3_data.png", X0, 1.45, 4.7, 3.6)
    add_text(s, X0 + 4.9, 1.45, 4.5, 3.7, [("Dataset 1: A73 drive (own)", {"bold": True, "color": DKORANGE, "size": 15}), ("15 segments at 1080p, 30 fps with GPS and IMU; 4 development (1.33 h) and 11 test segments (2.98 h)", {"size": 12.5}),
                                            ("Dataset 2: public sets", {"bold": True, "color": DKORANGE, "size": 15}), (fm("CULane [{3}], BDD100K [{10}] (lane and object), KITTI [{52}], comma2k19 [{45}] (radar labels), CARLA [{53}] (simulation)"), {"size": 12.5})], after=6)
    for k, (a, b) in enumerate([("15", "segments, 4.31 h"), ("87", "valid threats in test"), ("1 / 1 / 1", "driver / city / phone"), ("day", "daytime only")]):
        kpi(s, X0 + k * 2.37, 5.3, 2.2, 1.2, a, b)

    s = d.content(2, "Data Protection & Ethics", note_text("Data protection and ethics"))
    add_text(s, X0, Y0, W, 3.6, blk("Data protection and ethics")["on"], size=15, bullet=True, after=8)
    strip(s, X0, 5.7, W, 0.9, "Limits:", "faces and plates blurred with EgoBlur [%d]; blur recall was not measured (50-frame audit); the language-model service and its data terms were not recorded." % cite(50), size=13)

    # ================= 04 Experiments
    s = d.keep(16)
    set_lines(by_id(s, 4), ["Experimental environment and configuration", "Evaluation metrics and protocol"])
    set_notes(s, "Phần 4: thiết lập thí nghiệm và các thước đo.")

    s = d.content(3, "Experimental Setup", "Cấu hình thiết bị và các seed đã ghi. Chỉ nêu những gì có trong báo cáo (Appendix E).")
    rect(s, X0, 1.45, 4.55, 5.1)
    add_text(s, X0 + 0.15, 1.55, 4.3, 0.4, ["Environment"], size=16, bold=True, color=ORANGE)
    add_text(s, X0 + 0.15, 2.0, 4.3, 4.4, [("Phone", {"bold": True}), "Samsung Galaxy A73 (Snapdragon 778G): GPU delegate for the detector, Hexagon HTP for the lane model", ("PC", {"bold": True}), "RTX 5060 Ti under WSL for replays and latency; an RTX 4060 and a laptop CPU for some timings",
                                             ("Code", {"bold": True}), "repository branch final_RP; hashes of models recorded in Appendix B"], size=13, after=5)
    rect(s, X0 + 4.85, 1.45, 4.55, 5.1)
    add_text(s, X0 + 5.0, 1.55, 4.3, 0.4, ["Training and statistics"], size=16, bold=True, color=ORANGE)
    add_text(s, X0 + 5.0, 2.0, 4.3, 4.4, ["Lane student: 17 chosen of three seeds; CULane baselines 17, 29, 43", "Detector D-d: single seed 17", "Bootstrap: seed 74 or 75, 10,000 resamples (2,000 and seed 17 in pipeline studies)", fm("HTP calibration: 300 CULane images, seed 17; ONNX Runtime QNN provider [{42}]"), "Other seeds: not recorded in the sources"], size=13, bullet=True, after=6)

    s = d.content(3, "Evaluation Metrics & Protocol", note_text("How the evidence was produced"))
    for k, (n, h, a, b) in enumerate([("01", "False level-1 warnings per hour", fm("onsets labelled invalid per hour of drive; exact Poisson 95 % interval; Wilson interval [{49}] for proportions"), "lower is better; counted pessimistic, optimistic and estimate"),
                                      ("02", "Valid-threat onsets", "onsets labelled valid with a threat developed", "an onset count, not recall: one threat can give several onsets"),
                                      ("03", "LOSO score", "invalid onsets removed minus 10 × valid threats lost", "must be positive; one lost threat costs ten removals"),
                                      ("04", "Paired segment bootstrap", fm("difference of two systems, segments as the unit (bootstrap [{48}]); Cohen kappa [{47}] for labels"), "claim only when the 95 % interval excludes 0 under both countings")]):
        y = 1.45 + k * 1.3
        rect(s, X0, y, W, 1.2)
        add_text(s, X0 + 0.1, y + 0.25, 0.8, 0.7, [n], size=24, color=ORANGE, bold=True)
        add_text(s, X0 + 1.0, y + 0.05, W - 1.2, 0.4, [h], size=15, bold=True)
        add_text(s, X0 + 1.0, y + 0.45, W - 1.2, 0.35, [a], size=12.5)
        add_text(s, X0 + 1.0, y + 0.8, W - 1.2, 0.35, [b], size=11.5, color=GREY)

    # ================= 05 Results
    s = d.keep(19)
    set_lines(by_id(s, 4), ["Perception gates, range and TTC (RQ1)", "False warnings, warning time (RQ1, RQ2)", "Comparison, ablation, deployment (RQ3, RQ4)"])
    set_notes(s, "Phần 5: kết quả theo bốn câu hỏi nghiên cứu. Nhóm để cả kết quả không đạt trên slide.")

    s = d.content(4, "Perception Components: Gate Scorecard", note_text("Perception components"))
    sc = md_table(DR / "ch4a_perception.md", "| Component")
    want = [("Student validation F1", "Lane: student validation F1"), ("Line type, BDD100K", "Lane: line type (BDD100K)"), ("Lane change", "Lane: lane change"), ("D-b TFLite mAP50", "Object: D-b TFLite mAP50"),
            ("Fidelity of phone", "Object: fidelity of phone detector"), ("TRK-01", "Tracking: TRK-01 (PC tracker)"), ("v2m replaces", "Distance: v2m replaces app prior"), ("ekf_h replaces", "TTC: ekf_h replaces app TTC"),
            ("KITTI false warnings", "Phone KPI: KITTI false warnings"), ("INT-01", "Pipeline: INT-01")]
    rows = [["Component and gate", "Gate", "Result", "Verdict"]]
    colors = {}
    for key, label in want:
        r = next(x for x in sc[1:] if key.lower() in x[1].lower() or key.lower() in (x[0] + " " + x[1]).lower())
        rows.append([label, "", r[2].replace("(17/11)", "(earlier report)"), r[3]])
    gates = {"Lane: student validation F1": "≥ 0.755368", "Lane: line type (BDD100K)": "≥ 0.95", "Lane: lane change": "≥ 0.95", "Object: D-b TFLite mAP50": "≥ 0.5673", "Object: fidelity of phone detector": "≥ 0.4616",
             "Tracking: TRK-01 (PC tracker)": "registered", "Distance: v2m replaces app prior": "registered", "TTC: ekf_h replaces app TTC": "registered", "Phone KPI: KITTI false warnings": "≤ 1.0 per min", "Pipeline: INT-01": "≥ 29.5 fps"}
    for i, row in enumerate(rows[1:], start=1):
        row[1] = gates[row[0]]
        v = row[3]
        colors[(i, 3)] = GREEN if v.startswith("PASS") or v.startswith("ACCEPT") else DKORANGE
    table(s, X0, 1.45, [3.3, 1.5, 2.9, 1.7], rows, size=11, row_h=0.4, colors=colors)
    add_text(s, X0, 6.05, W, 0.5, ["Fails are shown on purpose: line type, lane change, phone-detector fidelity, the KITTI false-warning target and INT-01."], size=12, color=GREY)

    s = d.content(4, "Range & TTC Ladder", note_text("Range and TTC"))
    pic(s, DR / "charts/fig_ladder.png", X0, 1.45, 5.6, 5.1)
    add_text(s, X0 + 5.75, 1.45, 3.65, 5.1, blk("Range and TTC")["on"], size=12.5, bullet=True, after=7)

    s = bullets_slide(d, 4, "RQ1: Where False Warnings Come From", blk("RQ1: where false warnings")["on"], note_text("RQ1: where false warnings"), "charts/fig_rootcause.png", 4.9)

    sc431 = md_table(DR / "ch4b_warning.md", "Table 4.3.1")
    s = d.content(4, "RQ1: 43 Candidate Fixes, Almost All Failed", note_text("43 candidate fixes"))
    table(s, X0, 1.45, [2.3, 0.6, 2.4, 1.4, 2.7], [["Family", "Rows", "Scored on test", "Passed", "Best result"]] + [[r[0], r[1], r[2], r[3], r[4]] for r in sc431[1:]], size=9.5, row_h=0.5)
    strip(s, X0, 5.75, W, 0.85, "Reading:", "only the map gate S12 passed a zero-loss gate on the A73 test segments; every rule using camera quantities alone failed its offline gate on the A73 data. The 43 rows are in Appendix C (Table C.4.13).", size=12)

    s = bullets_slide(d, 4, "RQ1: The One Positive Result, with Its Caveats", blk("The one positive result")["on"], note_text("The one positive result"), "charts/fig_tradeoff.png", 4.4)

    s = bullets_slide(d, 4, "RQ2: Warning Time Lost by the Rule", blk("RQ2: the warning rule loses")["on"], note_text("RQ2: the warning rule loses"), "charts/fig_ncap.png", 4.6, strip_txt=("Standards:", fm("NHTSA NCAP [{33}] (2.1 / 2.0 / 2.4 s), Euro NCAP [{34}] (1.7 s), ISO 15623 [{31}]; our app warns at 2.7 s.")))
    s = bullets_slide(d, 4, "RQ2: Closed Loop in CARLA", blk("RQ2: closed loop")["on"], note_text("RQ2: closed loop"), "charts/fig_carla.png", 4.6)

    s = bullets_slide(d, 4, "RQ3: How the Comparison Was Set Up", blk("RQ3: how the comparison")["on"], note_text("RQ3: how the comparison"), None)

    t452 = md_table(DR / "ch4c_comparison_a75.md", "Table 4.5.2")
    sysrows = [[r[0].split(" (")[0]] + r[1:] for r in t452[1:] if r[0].split(" (")[0] in ("OURS", "OURS_PC", "OP", "FP", "LYNE", "VCA", "SDI", "LYNE_A", "VCA_A", "OADAS_A")]
    s = d.content(4, "RQ3: Comparison with Open-source Systems", note_text("RQ3 result"))
    kpi(s, X0, 1.45, 3.0, 1.15, "26.9 / h", "false level-1, OURS (CI 21.3 to 33.5)")
    kpi(s, X0 + 3.2, 1.45, 3.0, 1.15, "97", "valid-threat onsets, OURS")
    kpi(s, X0 + 6.4, 1.45, 3.0, 1.15, "1.1 / 4.1", "false per hour, OP / FP (tier B)")
    rows = [["System", "False L1 / h", "Poisson 95 % CI", "Valid-threat onsets", "Strict PPV"]]
    for r in sysrows:
        rows.append([r[0], r[1], r[4], r[5], r[7]])
    table(s, X0, 2.8, [1.8, 1.6, 2.2, 2.2, 1.6], rows, size=11, row_h=0.31)
    add_text(s, X0, 6.25, W, 0.4, ["Read as a trade-off against OP, FP, OURS_PC, LYNE_A, OADAS_A; against LYNE, SDI, VCA_A and PHONE_NAIVE no measurable valid-threat gain. Not a ranking."], size=11, color=GREY)

    s = d.content(4, "Comparison Clips: Tier A", note_text("Clips: tier A"))
    d.video(s, "pc_native_20261004_082052_0401_blur_busy.mp4", X0 + 0.7, 1.45, 8.0, 3.0, "busy window: most systems warning (segment 20261004_082052, t0 401 s)")
    d.video(s, "pc_native_20261004_082052_0090_blur_quiet.mp4", X0 + 2.7, 4.8, 4.0, 1.45, "quiet window: no system warning (t0 90 s)")
    add_text(s, X0, 6.62, W, 0.3, ["Windows chosen by number of warnings, not by correctness; warnings are not labelled in the clip."], size=10.5, color=GREY, align=PP_ALIGN.CENTER)

    s = d.content(4, "Comparison Clips: Tier B", note_text("Clips: tier B"))
    d.video(s, "pc_tierB_same_rule_20261004_082052_0000_blur_busy.mp4", X0 + 2.0, 1.45, 5.4, 3.04, "busy window (t0 0 s): OURS_PC, LYNE_B, VCA_B, SDI_B through our warning rule")
    d.video(s, "pc_tierB_same_rule_20261004_082052_0095_blur_quiet.mp4", X0 + 3.4, 4.8, 2.6, 1.46, "quiet window (t0 95 s)")
    add_text(s, X0, 6.62, W, 0.3, ["Windows chosen by number of warnings, not by correctness; warnings are not labelled in the clip."], size=10.5, color=GREY, align=PP_ALIGN.CENTER)

    t_ph = md_table(DR / "ch4c_comparison_a75.md", "Table 4.5.2")
    s = d.content(4, "RQ3: A Naive Baseline on the Same Phone", note_text("RQ3: a naive baseline"))
    ph = [r for r in t_ph[1:] if r[0] in ("PHONE_OURS", "PHONE_NAIVE", "LYNE_PHONE")]
    rows = [["System (6 segments)", "False L1 / h (pess.)", "Estimate", "Valid-threat onsets", "Nuisance / h", "Strict PPV"]] + [[r[0], r[1], r[3], r[5] if len(r) > 5 else "", r[6] if len(r) > 6 else "", r[7] if len(r) > 7 else ""] for r in ph]
    table(s, X0, 1.45, [2.2, 1.7, 1.2, 1.7, 1.3, 1.3], rows, size=12, row_h=0.45)
    add_text(s, X0, 3.3, W, 2.6, blk("RQ3: a naive baseline")["on"], size=14, bullet=True, after=7)

    s = d.content(4, "Clips: OURS, NAIVE, LYNE on the Phone", note_text("Clips: OURS, NAIVE and LYNE"))
    d.video(s, "phone_vs_phone_20261004_082052_0055_blur_busy.mp4", X0, 1.55, W, 1.76, "busy window (segment 20261004_082052, t0 55 s)")
    d.video(s, "phone_vs_phone_20261004_082052_0100_blur_quiet.mp4", X0, 3.7, W, 1.76, "quiet window: no system warning")
    add_text(s, X0, 5.85, W, 0.6, ["Panels: OURS_PHONE, NAIVE_PHONE, LYNE_PHONE. Windows chosen by number of warnings, not by correctness; warnings are not labelled in the clip."], size=11, color=GREY, align=PP_ALIGN.CENTER)

    s = bullets_slide(d, 4, "Ablation: the Lead-selection Rule", blk("Ablation: changing")["on"], note_text("Ablation: changing"), "charts/fig_a76_2x2.png", 4.6)

    s = d.content(4, "Error Analysis: What Invalid Warnings Look Like", "Ba frame đã làm mờ: (a) cảnh báo level 1 owner gán đúng và có threat phát triển; (b) và (c) cảnh báo level 1 owner gán sai. Báo cáo không nêu nguyên nhân riêng cho hai frame này; ở mức tổng thể §4.3.2 cho biết phần lớn cảnh báo sai là xe làn khác nằm trong đa giác làn.\n\nNếu bị hỏi: các frame được chọn minh họa, không phải số đo (§1.2, Figure 1.2); ảnh A73 chỉ xuất hiện sau khi làm mờ bằng EgoBlur (§3.6).")
    for k, (f, lab, col) in enumerate([("media/qual_a_correct.jpg", "(a) valid, threat developed (owner label)", GREEN), ("media/qual_b_invalid.jpg", "(b) invalid (owner label)", DKORANGE), ("media/qual_c_invalid.jpg", "(c) invalid (owner label)", DKORANGE)]):
        x = X0 + k * 3.15
        pic(s, DR / f, x, 1.45, 3.05, 2.9)
        rect(s, x, 4.4, 3.05, 0.4, fill=PEACH, line=None)
        add_text(s, x, 4.4, 3.05, 0.4, [lab], size=11.5, color=col, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, X0, 5.0, W, 1.5, ["Faces and licence plates blurred (EgoBlur); frames selected for illustration, not measured data.", "Most invalid onsets on the development segments are vehicles of other lanes inside the ego-lane polygon (62 invalid onsets, 53 from one segment)."], size=13, bullet=True, after=6)

    s = d.content(4, "RQ4: Real Time When Cool, Not When Hot", note_text("RQ4: runs in real time"))
    pic(s, DR / "charts/fig_fps_ladder.png", X0, 1.45, 4.6, 3.0)
    pic(s, DR / "charts/fig_thermal.png", X0 + 4.8, 1.45, 4.6, 3.0)
    for k, (a, b) in enumerate([("12.64 / 12.20 Hz", "cool phone, two runs (replay of one clip)"), ("9.80 / 5.17 Hz", "hot phone, thermal state MODERATE"), ("T15 not met", "15 Hz target (14.44 at best)")]):
        kpi(s, X0 + k * 3.2, 4.65, 3.0, 1.3, a, b)
    add_text(s, X0, 6.05, W, 0.5, ["The 560 s warning lost on a hot phone is a marginal event (minimum TTC 2.77 s against 2.7 s); every frame-rate number is a replay of one 20-minute clip."], size=11.5, color=GREY)

    s = d.content(4, "Demo & Deployment", note_text("The app on the phone"))
    pic(s, DR / "media/fig_app_storyboard.jpg", X0, 1.45, 6.1, 4.6)
    for k, (a, b) in enumerate([("L1 ≤ 2.7 s", "visual warning (TTC)"), ("L2 ≤ 1.5 s", "audible warning (IMMINENT)"), ("research prototype", "no safety claim")]):
        kpi(s, X0 + 6.3, 1.45 + k * 1.55, 3.1, 1.4, a, b)
    add_text(s, X0, 6.1, W, 0.5, ["Replay of 120 s of segment 20261004_082052 on the Android prototype (demo, not measured data); faces and plates blurred."], size=11.5, color=GREY)

    # ================= 06 Conclusion
    s = d.keep(25)
    set_lines(by_id(s, 4), ["Discussion of findings", "Limitations register and what the evaluation can tell", "Future work, timeline, acknowledgements, references"])
    set_notes(s, "Phần 6: kết luận. Nhóm trình bày thảo luận, trả lời bốn câu hỏi, rồi sổ hạn chế: hội đồng quan tâm hạn chế và khả năng đánh giá.")

    s = d.content(5, "Discussion", note_text("Answers to the four questions"))
    for k, (n, h, txt) in enumerate([("1", "Lead selection, not benchmark accuracy", "Perception meets most accuracy gates on public benchmarks, yet most false warnings are other-lane vehicles inside the ego-lane polygon; the lead rule is a measured lever (-9.4 false per hour at the cost of 44 valid-threat onsets)."),
                                    ("2", "The extra filters did not earn their place", "A naive box-scale TTC baseline had fewer invalid-labelled onsets but more nuisance onsets; the three parts it lacks were removed together, so none is isolated."),
                                    ("3", "Fixes are hard to confirm", "Of 43 candidate rows only S12 passed a zero-loss gate, with selection on reused segments and a failed on-device test: a hypothesis for a new drive."),
                                    ("4", "Timeliness is limited by design", "The 1.5 s audible rule loses 1.4 s and perception 0.6 s; the 40 m gate that removes false warnings caps the warning time at highway speed.")]):
        y = 1.45 + k * 1.3
        rect(s, X0, y, W, 1.2)
        add_text(s, X0 + 0.1, y + 0.2, 0.7, 0.8, [n], size=30, color=ORANGE, bold=True, align=PP_ALIGN.CENTER)
        add_text(s, X0 + 0.9, y + 0.05, W - 1.1, 0.4, [h], size=15, bold=True)
        add_text(s, X0 + 0.9, y + 0.45, W - 1.1, 0.75, [txt], size=12.5)

    s = d.content(5, "Conclusion", note_text("Answers to the four questions"))
    rows = [["Question", "Answer", "Evidence"],
            ["RQ1 false warnings", "Other-lane vehicles inside the ego-lane polygon cause most false warnings; only S12 passed a zero-loss gate on the test segments (a hypothesis); targets not met", "weak to moderate"],
            ["RQ2 limits", "The rule loses 1.4 s and perception 0.6 s; the audible level passes 0 of 7 NHTSA-style trials", "moderate"],
            ["RQ3 comparison", "A trade-off, not a ranking: 97 valid-threat onsets at 26.9 false per hour; the lead rule is a measured lever", "moderate to weak"],
            ["RQ4 feasibility", "10 Hz on a cool phone (12.64 and 12.20 Hz), not on a hot one (9.80 and 5.17 Hz)", "moderate"]]
    table(s, X0, 1.45, [1.9, 5.8, 1.7], rows, size=13, row_h=0.85)
    strip(s, X0, 5.7, W, 0.85, "Take-home:", "a trade-off and its limits, with no claim of safety.", size=15)

    # ---------- limitations register
    lim = blk("Limitations register: twelve limits")
    hdr = [c for c in lim["table"][0]]
    body = [[r[0], r[1], r[2], r[3]] for r in lim["table"][2:]]
    for part, chunk in enumerate((body[:6], body[6:])):
        s = d.content(5, "Limitations Register (%d/2)" % (part + 1), note_text("Limitations register: twelve limits"))
        table(s, X0, 1.45, [0.4, 2.4, 3.4, 3.2], [hdr] + chunk, size=11, row_h=0.72)
    def two_col(title, key, lt, rt, lsel, rsel):
        b = blk(key)
        s = d.content(5, title, note_text(key))
        left = [x.split(":", 1)[1].strip() for x in b["on"] if lsel(x)]
        right = [x.split(":", 1)[1].strip() for x in b["on"] if rsel(x)]
        if "not claim" in rt:
            right = [i.strip() for it in right for i in it.split("; ")]
        for k, (h, items) in enumerate([(lt, left), (rt, right)]):
            x = X0 + k * 4.75
            rect(s, x, 1.45, 4.65, 5.1)
            add_text(s, x + 0.15, 1.55, 4.3, 0.4, [h], size=17, bold=True, color=GREEN if k == 0 else DKORANGE)
            add_text(s, x + 0.15, 2.05, 4.35, 4.4, items, size=autosize(items, narrow=True), bullet=True, after=9)

    for key, title, fig in [("Limits 1 and 2", "Limits 1-2: Data and Labels", None), ("Limits 3 and 4", "Limits 3-4: Selection and Gate Power", None),
                            ("Limits 5 and 6", "Limits 5-6: Comparison and Attribution", None), ("Limits 7, 8 and 9", "Limits 7-9: Deployment, Targets, Privacy", None)]:
        b = blk(key)
        bullets_slide(d, 5, title, b["on"], note_text(key), fig, 3.9)
    two_col("What Our Evaluation Can and Cannot Tell", "What our evaluation can and cannot", "Can", "Cannot", lambda x: x.startswith("Can:"), lambda x: x.startswith("Cannot:"))
    two_col("Claims We Make and Do Not Make", "Claims we make", "We claim", "We do not claim", lambda x: x.startswith("We claim:"), lambda x: x.startswith("We do not claim:"))

    s = d.content(5, "Future Work", "Bước tiếp theo quan trọng nhất là một drive mới để kiểm tra S12 ngoài mẫu. Nhóm không claim an toàn và không claim cảnh báo va chạm sắp xảy ra trên đường thật.\n\nNếu bị hỏi: §6.4, §1.6.")
    add_text(s, X0, 1.45, 4.3, 0.4, ["Limitations"], size=16, bold=True, color=ORANGE)
    add_text(s, X0, 1.9, 4.3, 2.0, ["Data: one driver, one city, 4.31 h", "Method: LOSO covers only the margin m", "Evaluation: no hold-out, no miss rate"], size=15, bullet=True, after=6)
    for k, (h, txt) in enumerate([("Next steps", "A new drive day (another driver and phone), scored once under the rules registered here"), ("Development", "A lane or lead model trained with explicit opposite-carriageway labels; raw detection logging on the phone"),
                                  ("Vision", "A second labeller with a written guideline for the threat flag; maps of divided roads beyond one city")]):
        x = X0 + 4.5 + k * 1.65
        rect(s, x, 2.0, 1.55, 4.5)
        add_text(s, x + 0.05, 2.1, 1.45, 0.4, [h], size=14, bold=True, align=PP_ALIGN.CENTER)
        add_text(s, x + 0.08, 2.6, 1.4, 3.8, [txt], size=12, color=DARK)
    add_text(s, X0, 4.2, 4.3, 2.3, [("Not claimed", {"bold": True, "color": ORANGE, "size": 16}), ("safety", {"bullet": True}), ("imminent-collision warning on real roads", {"bullet": True}), ("generalisation beyond one city", {"bullet": True})], size=15, after=6)

    s = d.content(5, "Project Timeline & Milestones", "Các mốc có trong repo. Người phụ trách và ngày bảo vệ để điền trước buổi bảo vệ.")
    rows = [["Milestone", "Date", "Evidence", "Owner"],
            ["A73 drive recorded (15 segments)", "2026-10-04", "Section 4.1", "<owner>"],
            ["Earlier capstone report", "2026-11-17", "17/11 report", "<owner>"],
            ["Self-registered amendments 59 to 76, comparison scored", "2026-11-12 to 2026-11-26", "Appendix A", "<owner>"],
            ["Thesis and defence slides", "2026-11", "this report", "<owner>"],
            ["Defense", "<DD/MM/YYYY>", "-", "all"]]
    table(s, X0, 1.5, [3.8, 2.2, 1.9, 1.5], rows, size=13, row_h=0.6, hl_last=True)
    add_text(s, X0, 5.4, W, 1.0, ["Plan against what happened: the protocol file records all 76 amendments with dates; one risk handled was the post-hoc nature of some decisions, which are flagged in Appendix A."], size=12.5, color=GREY)

    s = d.keep(30)
    ps = by_id(s, 18).text_frame.paragraphs
    set_para_text(ps[1], "We are deeply grateful to our supervisor, Nguyễn Xuân Huy, and our external supervisor, Nguyễn Quốc Trung, for the guidance, feedback and encouragement throughout the project.")
    set_para_text(ps[2], "We also thank the lecturers of <Department>, our classmates, and our families for their support. <Add organisations that provided data or hardware.>")
    set_notes(s, "Cảm ơn FPT University, GVHD và giảng viên phản biện. (Điền tên khoa và các tổ chức hỗ trợ trước buổi bảo vệ.)")

    refs = {int(m.group(1)): m.group(2) for m in (re.match(r"\[(\d+)\] (.*)", l.strip()) for l in read(DR / "references.md").split(chr(10))) if m}
    inv = sorted(CITES.items(), key=lambda kv: kv[1])
    lines = ["[%d] %s" % (new, " ".join(refs[old].split())[:190]) for old, new in inv if old in refs]
    per = 12
    nparts = (len(lines) + per - 1) // per
    for k in range(nparts):
        s = d.content(5, "References (%d/%d)" % (k + 1, nparts) if nparts > 1 else "References", "Các tham khảo trích trên slide, đánh số theo thứ tự xuất hiện trong deck (IEEE); nội dung lấy từ danh sách tham khảo của báo cáo.")
        add_text(s, X0, Y0, W, 5.1, lines[k * per:(k + 1) * per], size=11, after=5)

    s = d.keep(32)
    set_value(by_id(s, 6), T("presented_short", "Nguyen Tran Minh Quan, Do Khang, Triet"))
    set_value(by_id(s, 8), T("sup_short", "Nguyễn Xuân Huy; external: Nguyễn Quốc Trung"))
    set_value(by_id(s, 10), T("date", "<DD/MM/YYYY>"))
    set_notes(s, "Cảm ơn hội đồng và mời đặt câu hỏi. Các slide dự phòng nằm sau slide này.")

    # ================= backup
    backups = [("B1", 4, "Backup: One System, Three Counts"), ("B2", 4, "Backup: What the Intervals Assume"), ("B3", 4, "Backup: Labels and Agreement"), ("B4", 4, "Backup: Bias Favouring OURS"),
               ("B5", 4, "Backup: openpilot and flowpilot"), ("B6", 4, "Backup: PC-to-phone Gap (attribution v28)"), ("B7", 4, "Backup: Lane Model Parity"), ("B8", 4, "Backup: Closed-loop CARLA"),
               ("B9", 4, "Backup: NHTSA-style Trials"), ("B10", 4, "Backup: Imminent Tier"), ("B11", 3, "Backup: Reproducibility"), ("B12", 1, "Backup: Related Work in One Slide"),
               ("B13", 4, "Backup: OURS_PC against OURS_PHONE (clips)"), ("B14", 5, "Backup: Numbers to Remember"), ("B15", 4, "Backup: Why Each Family of Fixes Failed")]
    for bid, sec, title in backups:
        b = next(x for x in MD if x["head"].startswith(bid + "."))
        if bid == "B13":
            s = d.content(sec, title, note_text(bid + "."))
            d.video(s, "ourspc_vs_oursphone_20261004_082052_0000_blur_busy.mp4", X0, 1.55, W, 2.6, "busy window (segment 20261004_082052, t0 0 s)")
            d.video(s, "ourspc_vs_oursphone_20261004_082052_0100_blur_quiet.mp4", X0, 4.5, W, 1.6, "quiet window")
            add_text(s, X0, 6.2, W, 0.4, ["Windows chosen by number of warnings, not by correctness; why 26.9 and 19.1 per hour differ is in Section 4.5.4."], size=11, color=GREY, align=PP_ALIGN.CENTER)
            continue
        fig = parse_visual_png(b["visual"])
        nt = note_text(bid + ".") or "Slide dự phòng: mở khi hội đồng hỏi; các con số lấy từ bảng tương ứng của báo cáo."
        bullets_slide(d, sec, title, b["on"], nt, fig, 4.2)

    d.finish(Path(args.out))
    print("wrote", args.out, "slides:", len(d.order))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", default=None)
    ap.add_argument("--team-json", default=None)
    build(ap.parse_args())
