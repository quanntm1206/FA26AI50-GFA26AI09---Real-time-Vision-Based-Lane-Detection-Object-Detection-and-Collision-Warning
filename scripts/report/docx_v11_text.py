"""Apply reviewed text patches to the thesis docx. Each anchor must match exactly once, or nothing is written.

  python scripts/report/docx_v11_text.py IN.docx OUT.docx --patches scripts/report/patches_v11.json [--log CHANGES.md]

Patch ops (JSON list, applied in order):
  {"op": "replace", "old": "<substring of one paragraph>", "new": "<text>"}
  {"op": "rename",  "para": "<whole paragraph text>", "new": "<text>"}                 (headings)
  {"op": "insert_before" | "insert_after", "para_startswith": "<start of anchor paragraph>",
   "style": "<paragraph style>", "text": "<text>"}
Every patch carries "why". The log lists, per patch, the digit tokens removed and added, so a number change that is
not intended shows up in review.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path

import docx
from docx.oxml.ns import qn

NUM = re.compile(r"\d+(?:[.,]\d+)*")


def all_paragraphs(d):
    body = d.element.body
    for p in body.iter(qn("w:p")):
        if any(a.tag == qn("w:sdtContent") for a in p.iterancestors()):
            continue
        yield docx.text.paragraph.Paragraph(p, d)


def digits(s: str) -> list[str]:
    return NUM.findall(s)


def set_text_keep_first_run(par, new: str) -> bool:
    """Write new text into the first run and drop the others. Returns True if inline formatting was merged."""
    runs = par.runs
    merged = len({(r.bold, r.italic, r.font.name, r.font.size) for r in runs}) > 1
    runs[0].text = new
    for r in runs[1:]:
        r._r.getparent().remove(r._r)
    return merged


def replace_in_paragraph(par, old: str, new: str) -> str:
    for r in par.runs:
        if old in r.text:
            r.text = r.text.replace(old, new, 1)
            return "in-run"
    full = par.text
    set_text_keep_first_run(par, full.replace(old, new, 1))
    return "runs merged (inline formatting of this paragraph reset)"


def new_paragraph_like(anchor, style: str, text: str, before: bool):
    el = copy.deepcopy(anchor._p)
    for child in list(el):
        if child.tag != qn("w:pPr"):
            el.remove(child)
    ppr = el.find(qn("w:pPr"))
    if ppr is not None:
        for tag in ("w:pStyle", "w:numPr", "w:pageBreakBefore", "w:keepNext"):
            for x in ppr.findall(qn(tag)):
                ppr.remove(x)
    (anchor._p.addprevious if before else anchor._p.addnext)(el)
    p = docx.text.paragraph.Paragraph(el, anchor._parent)
    p.style = style
    p.add_run(text)
    return p


def apply(d, patches: list[dict]) -> list[str]:
    log = []
    for i, pt in enumerate(patches, 1):
        op = pt["op"]
        paras = list(all_paragraphs(d))
        if op == "replace":
            hits = [p for p in paras if pt["old"] in p.text]
            if len(hits) != 1:
                raise SystemExit(f"patch {i} ({pt['why']}): 'old' matches {len(hits)} paragraphs: {pt['old'][:80]!r}")
            how = replace_in_paragraph(hits[0], pt["old"], pt["new"])
            removed, added = digits(pt["old"]), digits(pt["new"])
        elif op == "rename":
            hits = [p for p in paras if p.text.strip() == pt["para"]]
            if len(hits) != 1:
                raise SystemExit(f"patch {i} ({pt['why']}): 'para' matches {len(hits)} paragraphs: {pt['para']!r}")
            set_text_keep_first_run(hits[0], pt["new"])
            how, removed, added = "renamed", digits(pt["para"]), digits(pt["new"])
        elif op == "rename_nth":  # a paragraph whose whole text repeats (e.g. a table cell): pick the n-th match after an anchor
            start = [k for k, p in enumerate(paras) if p.text.strip() == pt["after"]]
            if len(start) != 1:
                raise SystemExit(f"patch {i} ({pt['why']}): 'after' matches {len(start)} paragraphs: {pt['after']!r}")
            hits = [p for p in paras[start[0] + 1:] if p.text.strip() == pt["para"]]
            if len(hits) < pt["n"]:
                raise SystemExit(f"patch {i} ({pt['why']}): only {len(hits)} matches of {pt['para']!r} after the anchor")
            set_text_keep_first_run(hits[pt["n"] - 1], pt["new"])
            how, removed, added = f"renamed match {pt['n']} after anchor", digits(pt["para"]), digits(pt["new"])
        elif op in ("insert_before", "insert_after"):
            hits = [p for p in paras if p.text.strip().startswith(pt["para_startswith"])]
            if len(hits) != 1:
                raise SystemExit(f"patch {i} ({pt['why']}): anchor matches {len(hits)} paragraphs: {pt['para_startswith']!r}")
            new_paragraph_like(hits[0], pt["style"], pt["text"], op == "insert_before")
            how, removed, added = f"{op} ({pt['style']})", [], digits(pt["text"])
        else:
            raise SystemExit(f"patch {i}: unknown op {op}")
        a_only = [x for x in added if x not in removed]
        r_only = [x for x in removed if x not in added]
        log.append(f"{i}. [{op}] {pt['why']} — {how}; digits removed {r_only or '-'}; digits added {a_only or '-'}")
    return log


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--patches", type=Path, required=True)
    ap.add_argument("--log", type=Path)
    a = ap.parse_args()
    d = docx.Document(str(a.inp))
    log = apply(d, json.loads(a.patches.read_text(encoding="utf-8")))
    d.save(str(a.out))
    text = "\n".join(log)
    print(text)
    if a.log:
        with a.log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n## Text pass ({a.inp.name} -> {a.out.name}, {a.patches.name})\n{text}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
