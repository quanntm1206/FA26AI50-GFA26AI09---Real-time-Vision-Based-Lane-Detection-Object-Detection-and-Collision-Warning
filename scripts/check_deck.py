"""Check the built defence deck: numbers vs the thesis, leftover template placeholders, missing speaker notes.

  python scripts/check_deck.py <deck.pptx>

Numbers on slides and in notes must occur in docs/reports/final/capstone_drafts/*.md (same rule as check_slides.py). Text in square brackets that comes from the template
(for example "[Student 1]") is reported; text in angle brackets (<...>) is a placeholder the owner fills on purpose and is only counted.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from pptx import Presentation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_slides as cs  # noqa: E402


def slide_text(slide) -> str:
    out = []
    for sh in slide.shapes:
        if sh.has_text_frame:
            out.append(sh.text_frame.text)
        if sh.has_table:
            for row in sh.table.rows:
                out += [c.text for c in row.cells]
    return "\n".join(out)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    prs = Presentation(sys.argv[1])
    corpus = ""
    for f in cs.DRAFTS.glob("*.md"):
        corpus += f.read_text(encoding="utf-8", errors="ignore") + "\n"
    for f in (cs.DRAFTS / "appendix_moved").glob("*.md"):
        corpus += f.read_text(encoding="utf-8", errors="ignore") + "\n"
    known = cs.tokens(corpus)
    bad = 0
    angle = 0
    for i, s in enumerate(prs.slides, start=1):
        txt = slide_text(s)
        notes = s.notes_slide.notes_text_frame.text if s.has_notes_slide else ""
        title = next((sh.text_frame.text for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip()), "")[:40]
        if not notes.strip():
            print(f"slide {i} ({title}): no speaker notes")
        angle += len(re.findall(r"<[^<>]{2,40}>", txt))
        br = [m for m in re.findall(r"\[[A-Za-z][^\]]{2,60}\]", txt) if not re.fullmatch(r"\[\d+\]", m) and not re.fullmatch(r"\[\d+\],\s*\[\d+\]", m)]
        if br:
            print(f"slide {i} ({title}): template-style brackets {br[:3]}")
        text = cs.clean(txt + "\n" + notes)
        miss = sorted({t for t, alts in cs.variants(text) if not (alts & known) and not (len(t) == 1 and t.isdigit()) and not re.fullmatch(r"0\d", t)})
        if miss:
            bad += len(miss)
            print(f"slide {i} ({title}): numbers not in the thesis sources: {', '.join(miss)}")
    print(f"{len(prs.slides)} slides, {angle} <placeholders>, {bad} unmatched numbers")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
