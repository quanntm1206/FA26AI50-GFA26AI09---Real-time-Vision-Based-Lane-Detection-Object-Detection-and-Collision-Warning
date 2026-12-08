"""Form fixes for the hand-written thesis docx (v10 -> v11). Text is never reworded here; numbers never change.

  python scripts/report/docx_v11_form.py IN.docx OUT.docx [--log docs/reports/thesis_v11_changes.md]
  python scripts/report/docx_v11_form.py --compare-captions A.docx B.docx

Edits (each logged):
  1. caption ordinals -> SEQ fields (one identifier per caption prefix, e.g. T_4, F_6, T_C_3), label wrapped in a bookmark;
     a prefix whose ordinals are not 1..n in document order is left literal (no silent renumbering).
  2. in-text "Table X.Y" / "Figure X.Y" that lies inside one run and has a caption bookmark -> REF field (cached text unchanged).
  3. the empty paragraph between the TOC and the Acknowledgement (it pushed a blank page) is removed.
  4. table text 8 pt -> 9 pt; header row repeats; rows do not split; table captions keep with next; figure keeps with its caption.
  5. caption styles 10 pt with bold label; space before Heading 2/3/4 = 12/10/8 pt.
  5b. every chapter (I.-IX.) starts on a new page.
  6. unnumbered Heading 4 under a numbered Heading 3 get "<h3>.<k>" numbers.
  7. core title set.
Word must update the fields afterwards (scripts/report/word_update_fields.ps1).
"""
from __future__ import annotations

import argparse
import copy
import re
from collections import defaultdict
from pathlib import Path

import docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

CAP = re.compile(r"^(Table|Figure) ((?:\d+|[A-Z])(?:\.\d+)*)\.(\d+)\.")
INTEXT = re.compile(r"\b(Table|Figure) ((?:\d+|[A-Z])(?:\.\d+)+)\b")
CAP_STYLES = ("TableCap", "FigCap")
TITLE = "Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance"


def seq_id(kind: str, prefix: str) -> str:
    return ("T_" if kind == "Table" else "F_") + prefix.replace(".", "_")


def bm_name(kind: str, prefix: str, n: str) -> str:
    return f"_Ref{kind[0]}_{prefix.replace('.', '_')}_{n}"


def _run(text: str, like=None, bold: bool | None = None):
    r = OxmlElement("w:r")
    if like is not None and like.find(qn("w:rPr")) is not None:
        r.append(copy.deepcopy(like.find(qn("w:rPr"))))
    if bold:
        rpr = r.find(qn("w:rPr"))
        if rpr is None:
            rpr = OxmlElement("w:rPr")
            r.insert(0, rpr)
        rpr.append(OxmlElement("w:b"))
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = text
    r.append(t)
    return r


def _fld(kind: str, like=None, bold=None, instr: str | None = None):
    r = _run("", like, bold)
    r.remove(r.find(qn("w:t")))
    if instr is not None:
        it = OxmlElement("w:instrText")
        it.set(qn("xml:space"), "preserve")
        it.text = instr
        r.append(it)
    else:
        fc = OxmlElement("w:fldChar")
        fc.set(qn("w:fldCharType"), kind)
        r.append(fc)
    return r


def field_runs(instr: str, cached: str, like=None, bold=None) -> list:
    return [_fld("begin", like, bold), _fld("", like, bold, instr=f" {instr} "), _fld("separate", like, bold),
            _run(cached, like, bold), _fld("end", like, bold)]


def split_single_run_paragraph_text(r_el) -> str:
    return "".join(t.text or "" for t in r_el.iter(qn("w:t")))


class Fixer:
    def __init__(self, path: Path):
        self.d = docx.Document(str(path))
        self.log: list[str] = []
        self.bm_id = 9000
        self.labels: dict[str, str] = {}  # "Table 4.3" -> bookmark name

    def note(self, msg: str) -> None:
        self.log.append(msg)

    def captions(self):
        return [p for p in self.d.paragraphs if p.style.name in CAP_STYLES and CAP.match(p.text)]

    # 1. captions
    def fix_captions(self) -> None:
        caps = self.captions()
        seen = defaultdict(list)
        for p in caps:
            m = CAP.match(p.text)
            seen[(m.group(1), m.group(2))].append(int(m.group(3)))
        ok = {k for k, v in seen.items() if v == list(range(1, len(v) + 1))}
        for k, v in seen.items():
            if k not in ok:
                self.note(f"caption prefix {k[0]} {k[1]}: ordinals {v} not 1..n, left literal")
        for p in caps:
            m = CAP.match(p.text)
            kind, prefix, n = m.group(1), m.group(2), m.group(3)
            label = f"{kind} {prefix}.{n}"
            runs = p._p.findall(qn("w:r"))
            first = runs[0]
            full = "".join(split_single_run_paragraph_text(r) for r in runs)
            rest = full[m.end():]
            for r in runs:
                p._p.remove(r)
            bm = bm_name(kind, prefix, n)
            start = OxmlElement("w:bookmarkStart")
            start.set(qn("w:id"), str(self.bm_id))
            start.set(qn("w:name"), bm)
            end = OxmlElement("w:bookmarkEnd")
            end.set(qn("w:id"), str(self.bm_id))
            self.bm_id += 1
            new = [start, _run(f"{kind} {prefix}.", first, True)]
            if (kind, prefix) in ok:
                new += field_runs(f"SEQ {seq_id(kind, prefix)} \\* ARABIC", n, first, True)
            else:
                new.append(_run(n, first, True))
            new += [end, _run(".", first, True), _run(rest, first)]
            for el in new:
                p._p.append(el)
            self.labels[label] = bm
        self.note(f"captions converted: {len(caps)} ({len(ok)} prefixes with SEQ fields)")

    # 2. in-text references
    def fix_refs(self) -> None:
        body = self.d.element.body
        done = skipped = 0
        for p in body.iter(qn("w:p")):
            if any(a.tag == qn("w:sdtContent") for a in p.iterancestors()):
                continue  # TOC / lists
            ps = p.find(qn("w:pPr"))
            sty = ps.find(qn("w:pStyle")).get(qn("w:val")) if ps is not None and ps.find(qn("w:pStyle")) is not None else ""
            if sty in CAP_STYLES:
                continue
            for r in list(p.findall(qn("w:r"))):
                ts = r.findall(qn("w:t"))
                if len(ts) != 1 or r.find(qn("w:fldChar")) is not None:
                    continue
                text = ts[0].text or ""
                parts, pos = [], 0
                for m in INTEXT.finditer(text):
                    lab = f"{m.group(1)} {m.group(2)}"
                    if lab not in self.labels:
                        skipped += 1
                        continue
                    parts.append(("t", text[pos:m.start()]))
                    parts.append(("f", lab))
                    pos = m.end()
                if not parts:
                    continue
                parts.append(("t", text[pos:]))
                idx = list(p).index(r)
                p.remove(r)
                for kind, val in parts:
                    els = [_run(val, r)] if kind == "t" else field_runs(f"REF {self.labels[val]} \\h", val, r)
                    if kind == "t" and not val:
                        continue
                    for el in els:
                        p.insert(idx, el)
                        idx += 1
                    done += kind == "f"
        self.note(f"in-text references -> REF fields: {done}; references without a caption bookmark left as text: {skipped}")

    # 3. blank pages
    def fix_toc_tails(self) -> None:
        """The empty closing paragraph of a TOC/list content control can spill onto a page of its own when the list fills
        the page and the next heading has 'page break before'. Shrink it to 1 pt with no spacing."""
        n = 0
        for sdt in self.d.element.body.findall(qn("w:sdt")):
            content = sdt.find(qn("w:sdtContent"))
            ps = content.findall(qn("w:p")) if content is not None else []
            if not ps or "".join(t.text or "" for t in ps[-1].iter(qn("w:t"))).strip():
                continue
            p = ps[-1]
            ppr = p.find(qn("w:pPr"))
            if ppr is None:
                ppr = OxmlElement("w:pPr")
                p.insert(0, ppr)
            for tag in ("w:spacing", "w:rPr"):
                old = ppr.find(qn(tag))
                if old is not None:
                    ppr.remove(old)
            sp = OxmlElement("w:spacing")
            sp.set(qn("w:before"), "0")
            sp.set(qn("w:after"), "0")
            sp.set(qn("w:line"), "20")
            sp.set(qn("w:lineRule"), "exact")
            ppr.append(sp)
            rpr = OxmlElement("w:rPr")
            sz = OxmlElement("w:sz")
            sz.set(qn("w:val"), "2")
            rpr.append(sz)
            ppr.append(rpr)
            for r in p.findall(qn("w:r")):
                rp = r.find(qn("w:rPr"))
                if rp is None:
                    rp = OxmlElement("w:rPr")
                    r.insert(0, rp)
                for old in rp.findall(qn("w:sz")):
                    rp.remove(old)
                s2 = OxmlElement("w:sz")
                s2.set(qn("w:val"), "2")
                rp.append(s2)
            n += 1
        self.note(f"TOC/list closing paragraphs shrunk to 1 pt: {n}")

    def fix_blank_page(self) -> None:
        body = self.d.element.body
        kids = list(body)
        for i, el in enumerate(kids):
            if el.tag == qn("w:p") and "Acknowledgement" in "".join(t.text or "" for t in el.iter(qn("w:t"))):
                prev = kids[i - 1]
                empty = not "".join(t.text or "" for t in prev.iter(qn("w:t"))).strip()
                if prev.tag == qn("w:p") and empty and prev.find(".//" + qn("w:drawing")) is None \
                        and prev.find(".//" + qn("w:sectPr")) is None:
                    body.remove(prev)
                    self.note("removed the empty paragraph before 'Acknowledgement' (blank page)")
                return
        self.note("blank-page paragraph not found")

    # 4. tables
    def fix_tables(self, table_half_pt: str = "18", cant_split: bool = True) -> None:
        n_runs = 0
        for t in self.d.tables:
            rows = t._tbl.findall(qn("w:tr"))
            for i, tr in enumerate(rows):
                trpr = tr.find(qn("w:trPr"))
                if trpr is None:
                    trpr = OxmlElement("w:trPr")
                    tr.insert(0, trpr)
                if cant_split and trpr.find(qn("w:cantSplit")) is None:
                    trpr.append(OxmlElement("w:cantSplit"))
                if i == 0 and len(rows) > 2 and trpr.find(qn("w:tblHeader")) is None:
                    trpr.append(OxmlElement("w:tblHeader"))
            for sz in t._tbl.iter(qn("w:sz")):
                if sz.getparent().tag == qn("w:rPr") and sz.get(qn("w:val")) == "16":
                    sz.set(qn("w:val"), table_half_pt)
                    n_runs += 1
            for sz in t._tbl.iter(qn("w:szCs")):
                if sz.get(qn("w:val")) == "16":
                    sz.set(qn("w:val"), table_half_pt)
        paras = self.d.paragraphs
        for i, p in enumerate(paras):
            if p.style.name == "TableCap":
                p.paragraph_format.keep_with_next = True
            if p.style.name == "FigCap" and i > 0 and "graphicData" in paras[i - 1]._p.xml:
                paras[i - 1].paragraph_format.keep_with_next = True
        self.note(f"tables: {len(self.d.tables)}; 8 pt -> {int(table_half_pt) / 2:g} pt size elements: {n_runs}; header rows repeat"
                  + ("; rows do not split" if cant_split else ""))

    # 5. styles
    def fix_styles(self) -> None:
        for name in CAP_STYLES:
            self.d.styles[name].font.size = Pt(10)
        for name, before in (("Heading 2", 12), ("Heading 3", 10), ("Heading 4", 8)):
            self.d.styles[name].paragraph_format.space_before = Pt(before)
        self.note("caption styles 10 pt (label bold); space before H2/H3/H4 = 12/10/8 pt")

    # 5b. every chapter (Heading 1 "I." .. "IX.") starts on a new page
    def fix_chapter_breaks(self) -> None:
        n = 0
        for p in self.d.paragraphs:
            if p.style.name == "Heading 1" and re.match(r"^[IVX]+\.\s", p.text) and not p.paragraph_format.page_break_before:
                p.paragraph_format.page_break_before = True
                n += 1
        self.note(f"chapters set to start on a new page: {n}")

    # 6. H4 numbering
    def fix_h4(self) -> None:
        h3num, k, changed = None, 0, []
        for p in self.d.paragraphs:
            s = p.style.name
            if s in ("Heading 1", "Heading 2"):
                h3num, k = None, 0
            elif s == "Heading 3":
                m = re.match(r"^(\d+\.\d+)\s", p.text)
                h3num, k = (m.group(1) if m else None), 0
            elif s == "Heading 4":
                k += 1
                if h3num and not re.match(r"^\d", p.text):
                    old = p.text
                    p.runs[0].text = f"{h3num}.{k} " + p.runs[0].text
                    changed.append(f"'{old}' -> '{p.text}'")
        self.note(f"Heading 4 numbered: {len(changed)}" + "".join(f"\n  - {c}" for c in changed))

    def run(self, out: Path, table_pt: float = 9.0, cant_split: bool = True) -> None:
        self.fix_captions()
        self.fix_refs()
        self.fix_blank_page()
        self.fix_toc_tails()
        self.fix_tables(str(int(round(table_pt * 2))), cant_split)
        self.fix_styles()
        self.fix_chapter_breaks()
        self.fix_h4()
        self.d.core_properties.title = TITLE
        self.d.save(str(out))


def caption_texts(path: Path) -> list[str]:
    d = docx.Document(str(path))
    return [p.text.strip() for p in d.paragraphs if p.style.name in CAP_STYLES and CAP.match(p.text)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--log", type=Path)
    ap.add_argument("--compare-captions", action="store_true")
    ap.add_argument("--table-pt", type=float, default=9.0)
    ap.add_argument("--allow-row-split", action="store_true", help="do not set 'cantSplit' on table rows")
    a = ap.parse_args()
    if a.compare_captions:
        x, y = caption_texts(a.inp), caption_texts(a.out)
        same = sum(1 for i, j in zip(x, y) if i == j)
        print(f"captions: {len(x)} vs {len(y)}; identical text: {same}")
        for i, j in zip(x, y):
            if i != j:
                print(f"  DIFF\n    {i[:120]}\n    {j[:120]}")
        return 0 if same == len(x) == len(y) else 1
    f = Fixer(a.inp)
    f.run(a.out, a.table_pt, not a.allow_row_split)
    text = "\n".join(f"- {m}" for m in f.log)
    print(text)
    if a.log:
        a.log.parent.mkdir(parents=True, exist_ok=True)
        with a.log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n## Form pass ({a.inp.name} -> {a.out.name})\n{text}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
