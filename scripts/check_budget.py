"""Budget check for the thesis chapters (SPEC.md section 2): body words, tables and figures per chapter.

Body words exclude table rows, [src: ...] tags, HTML comments, image lines and headings' markdown marks. A chapter fails when it is more than 10 % over its
word budget or over its table / figure budget. Missing files are reported (not failed) so the check can run while chapters are being written.

  python scripts/check_budget.py [--dir docs/reports/final/capstone_drafts]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# file -> (words, tables, figures)
BUDGET = {
    "front_matter.md": (700, 1, 0),
    "ch1_introduction.md": (1700, 0, 2),
    "ch2_background.md": (2000, 2, 0),
    "ch3_method.md": (5300, 5, 4),
    "ch4a_perception.md": (4700, 9, 3),      # 4.1 + 4.2
    "ch4b_warning.md": (5000, 6, 5),         # 4.3 + 4.4
    "ch4c_comparison_a75.md": (4300, 5, 3),  # 4.5
    "ch5_deployment.md": (2750, 4, 4),
    "ch6_conclusion.md": (1450, 1, 0),
}
CAP_WORDS = 27000
TAG = re.compile(r"\[src:[^\]]*\]")
COMMENT = re.compile(r"<!--.*?-->", re.S)


def measure(text: str) -> tuple[int, int, int]:
    text = COMMENT.sub("", text)
    text = TAG.sub("", text)
    words, tables, figs, in_table = 0, 0, 0, False
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("|"):
            if not in_table:
                tables += 1
                in_table = True
            continue
        in_table = False
        if s.startswith("!["):
            figs += 1
            continue
        words += len(re.sub(r"[#>*`_]", " ", s).split())
    return words, tables, figs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("docs/reports/final/capstone_drafts"))
    a = ap.parse_args()
    bad, total = 0, 0
    print(f"{'file':26} {'words':>6}/{'budget':<6} {'tables':>6}/{'bud':<4} {'figs':>4}/{'bud':<4} status")
    for name, (bw, bt, bf) in BUDGET.items():
        p = a.dir / name
        if not p.is_file():
            print(f"{name:26} {'-':>6}/{bw:<6} {'-':>6}/{bt:<4} {'-':>4}/{bf:<4} missing")
            continue
        w, t, f = measure(p.read_text(encoding="utf-8"))
        total += w
        ok = w <= bw * 1.10 and t <= bt and f <= bf
        bad += not ok
        print(f"{name:26} {w:>6}/{bw:<6} {t:>6}/{bt:<4} {f:>4}/{bf:<4} {'ok' if ok else 'OVER'}")
    print(f"total body words {total} (cap {CAP_WORDS})")
    if total > CAP_WORDS:
        bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
