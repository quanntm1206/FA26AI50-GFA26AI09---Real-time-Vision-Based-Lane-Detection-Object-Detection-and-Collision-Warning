"""Check the thesis body against canonical_numbers.json (SPEC.md section 5).

For every canonical number: (1) with required=true the rendered value must appear in at least one chapter file; (2) a stale rendering (an earlier value
that was replaced) must not appear next to the words "per hour" or "/h" or "false". Prints findings, exits 1 on a missing required value or a stale hit.

  python scripts/check_numbers.py [--dir docs/reports/final/capstone_drafts]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

CH = ["ch1_introduction.md", "ch2_background.md", "ch3_method.md", "ch4a_perception.md", "ch4b_warning.md", "ch4c_comparison_a75.md",
      "ch5_deployment.md", "ch6_conclusion.md", "front_matter.md"]

# Sentences that cite an old value on purpose, to say what changed. A stale hit whose context contains one of these phrases is
# reported as ALLOWED and does not count as a problem. Keep each entry tied to one canonical key.
ALLOW_STALE_CONTEXT = {
    "a75_ours_minus_ours_pc_ci": ["moved the interval of OURS minus OURS_PC from", "without batch b3 the interval was"],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("docs/reports/final/capstone_drafts"))
    a = ap.parse_args()
    nums = json.loads((a.dir / "canonical_numbers.json").read_text(encoding="utf-8"))
    texts = {n: (a.dir / n).read_text(encoding="utf-8") for n in CH if (a.dir / n).is_file()}
    bad = 0
    for key, d in nums.items():
        hit = [n for n, t in texts.items() if d["render"] in t]
        if d["required"] and texts and not hit:
            print(f"MISSING  {key}: {d['render']} ({d['what']})")
            bad += 1
        for st in d["stale"]:
            for n, t in texts.items():
                for m in re.finditer(re.escape(st), t):
                    ctx = t[max(0, m.start() - 60): m.end() + 60].replace("\n", " ")
                    if re.search(r"per hour|/h|false|invalid", ctx):
                        if any(ph in ctx for ph in ALLOW_STALE_CONTEXT.get(key, [])):
                            print(f"ALLOWED  {key}: '{st}' in {n} (deliberate mention of the old value)")
                            continue
                        print(f"STALE    {key}: '{st}' in {n}: ...{ctx}...")
                        bad += 1
    print(f"checked {len(nums)} canonical numbers in {len(texts)} files; {bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
