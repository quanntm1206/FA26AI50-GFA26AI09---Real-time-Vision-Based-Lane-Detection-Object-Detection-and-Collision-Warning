"""Check that every number in the defence slides and the Q&A file also occurs in the thesis sources.

  python scripts/check_slides.py

Numbers that are slide numbers, section / table / figure numbers, clip names, dates, file names and amendment numbers are removed first.
What is left (decimals, counts, percentages) must occur as a token in docs/reports/final/capstone_drafts/*.md (including appendices) after
thousand separators are removed. Unmatched numbers are listed; they are either typos or new numbers that must not be on a slide.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFTS = ROOT / "docs/reports/final/capstone_drafts"
FILES = [ROOT / "docs/reports/final/slides/slides_ai_content.md", ROOT / "docs/reports/final/slides/qa_hard_questions.md"]
TOKEN = re.compile(r"(?<![\w.])[-−]?\d+(?:[.,]\d+)?(?![\w])")


def tokens(text: str) -> set[str]:
    """Number tokens as written in the thesis (English decimals, thousand separators removed)."""
    text = text.replace("−", "-").replace(" ", " ")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return {t.lstrip("-") for t in TOKEN.findall(text)}


def variants(text: str) -> list[tuple[str, set[str]]]:
    """Tokens of a slide or Q&A file, each with the readings it may have (a Vietnamese decimal comma is read as a point)."""
    text = text.replace("−", "-").replace(" ", " ")
    out = []
    for t in TOKEN.findall(text):
        t = t.lstrip("-")
        alts = {t}
        if "," in t:
            a, b = t.split(",", 1)
            alts |= {f"{a}.{b}", a + b}
        out.append((t, alts))
    return out


def clean(text: str) -> str:
    text = re.sub(r"`[^`]*`", " ", text)                     # code, file names, clip names
    text = re.sub(r"^## (Slide|B)\s?\d+[a-z]?\.", "##", text, flags=re.M)
    text = re.sub(r"\b(Table|Figure|Tables|Figures|Section|Sections|Appendix|Slide|Slides|amendment|amendments|addendum|RQ|C|B|A|D|E|F|G|H|S|R|V|T|L|v|F13|step|Step)\s?[A-Z]?[\d.]+[a-z]?(?:\s?(?:and|to|,)\s?\d+[a-z]?)*", " ", text)
    text = re.sub(r"§\s?[\d.]+(?:[ ,]*(?:and|to)?\s*[\d.]+)*", " ", text)
    text = re.sub(r"\b\d{8}_\d{6}\b|\b20\d\d-\d\d-\d\d\b|\b17 November 2026\b", " ", text)
    text = re.sub(r"FA26AI\d+(?:_GFA26AI\d+)?", " ", text)
    return text


def main() -> int:
    corpus = ""
    for f in DRAFTS.glob("*.md"):
        corpus += f.read_text(encoding="utf-8", errors="ignore") + "\n"
    for f in (DRAFTS / "appendix_moved").glob("*.md"):
        corpus += f.read_text(encoding="utf-8", errors="ignore") + "\n"
    known = tokens(corpus)
    bad = 0
    for f in FILES:
        text = clean(f.read_text(encoding="utf-8"))
        seen = variants(text)
        miss = sorted({t for t, alts in seen if not (alts & known) and not (len(t) == 1 and t.isdigit())})
        print(f"{f.name}: {len(seen)} numbers, {len(miss)} not found in the thesis sources")
        if miss:
            print("  ", ", ".join(miss))
        bad += len(miss)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
