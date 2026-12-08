"""Map each protocol amendment number to the first commit that names it, from the git history.

  python scripts/report/amendment_commits.py [--ref HEAD] [--out docs/reports/amendment_commits.csv]

The protocol file has no outside time stamp; this table shows the order in which amendments entered the repository.
Columns: amendment, first_commit, date (author date, ISO), protocol_first (1 if the first commit subject starts with
"protocol:", i.e. the rule was committed before the change that implements it), n_commits, first_subject.
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
from pathlib import Path

PAT = re.compile(r"\bamendments? (\d{1,3})(?:\b|[a-z_])", re.I)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--out", type=Path, default=Path("docs/reports/amendment_commits.csv"))
    a = ap.parse_args()
    log = subprocess.run(["git", "log", "--reverse", "--format=%h\t%aI\t%s", a.ref], check=True, capture_output=True,
                         text=True, encoding="utf-8").stdout.splitlines()
    first: dict[int, tuple[str, str, str]] = {}
    count: dict[int, int] = {}
    for line in log:
        h, date, subj = line.split("\t", 2)
        for m in PAT.finditer(subj):
            n = int(m.group(1))
            count[n] = count.get(n, 0) + 1
            first.setdefault(n, (h, date, subj))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["amendment", "first_commit", "date", "protocol_first", "n_commits", "first_subject"])
        for n in sorted(first):
            h, date, subj = first[n]
            w.writerow([n, h, date, int(subj.lower().startswith("protocol:")), count[n], subj])
    proto = sum(1 for n in first if first[n][2].lower().startswith("protocol:"))
    missing = [n for n in range(1, 80) if n not in first]
    print(f"amendments with a commit: {len(first)} (1-79 missing: {len(missing)}); first commit is a 'protocol:' entry: {proto}")
    if missing:
        print("missing:", ",".join(map(str, missing)))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
