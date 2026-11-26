"""Replace image lines whose PNG does not exist with a text placeholder block (owner decision 2026-11-26), and restore the image line when it does.

  python scripts/figure_placeholders.py [--dir docs/reports/final/capstone_drafts] [--check]

An image line  ![Figure 4.3.1. caption](charts/fig_x.png)  with no charts/fig_x.png becomes
  > **[Figure placeholder] Figure 4.3.1. caption** Draw per `charts/FIGURE_SPECS.md` (fig_x). <!--fig:fig_x-->
and the block is turned back into the image line when the file appears. --check only reports.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

IMG = re.compile(r"^!\[(?P<cap>[^\]]*)\]\((?P<path>charts/(?P<id>fig_[A-Za-z0-9_]+)\.png)\)\s*$")
PH = re.compile(r"^> \*\*\[Figure placeholder\] (?P<cap>.*?)\*\* Draw per `charts/FIGURE_SPECS\.md` \((?P<id>fig_[A-Za-z0-9_]+)\)\. <!--fig:(?P=id)-->\s*$")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("docs/reports/final/capstone_drafts"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    missing = 0
    for f in sorted(a.dir.glob("ch*.md")):
        raw = f.read_text(encoding="utf-8")
        lines, changed = raw.split("\n"), False
        for i, l in enumerate(lines):
            m = IMG.match(l.rstrip("\r"))
            if m and not (a.dir / "charts" / f"{m['id']}.png").is_file():
                missing += 1
                lines[i] = f"> **[Figure placeholder] {m['cap']}** Draw per `charts/FIGURE_SPECS.md` ({m['id']}). <!--fig:{m['id']}-->"
                changed = True
                continue
            m = PH.match(l.rstrip("\r"))
            if m and (a.dir / "charts" / f"{m['id']}.png").is_file():
                lines[i] = f"![{m['cap']}](charts/{m['id']}.png)"
                changed = True
            elif m:
                missing += 1
        if changed and not a.check:
            f.write_text("\n".join(lines), encoding="utf-8")
    print(f"figure placeholders remaining: {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
