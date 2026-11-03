"""Check the final report outline against docs/key_numbers.json: every {K:id} must exist and still match its source file,
and every chart: path must exist. Prints the {{NAME}} placeholders still open.
  python build_final_report.py check"""
import json, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FINAL = REPO / "docs" / "reports" / "final"
NUMBERS = REPO / "docs" / "key_numbers.json"
ROOTS = {"git": REPO, "local_d4": Path("D:/FA26AI71_d4"), "local_quan": Path("E:/FA26AI71_Quan/artifacts")}
KEY = re.compile(r"\{K:([a-z0-9_]+)\}")
OPEN = re.compile(r"\{\{([A-Z0-9_]+)\}\}")
PNG = re.compile(r"`([\w/.\-]+\.png)`")


def resolve(doc, path):
    for k in path:
        doc = doc[k]
    return doc


def check():
    numbers = {n["id"]: n for n in json.loads(NUMBERS.read_text(encoding="utf-8")) if "id" in n}
    bad, seen, holes = [], set(), set()
    for md in sorted(FINAL.glob("*.md")):
        text = md.read_text(encoding="utf-8")
        seen |= set(KEY.findall(text))
        holes |= set(OPEN.findall(text))
        for png in PNG.findall(text):
            hits = [p for base in ("docs/reports", "docs/reports/task2/Task2_Report_charts/figures") for p in [REPO / base / png] if p.exists()]
            if not hits:
                bad.append(f"{md.name}: missing chart {png}")
    for k in sorted(seen):
        if k not in numbers:
            bad.append(f"unknown id {k}")
            continue
        n = numbers[k]
        value = resolve(json.loads((ROOTS[n["where"]] / n["file"]).read_text(encoding="utf-8")), n["key"])
        if value != n["value"]:
            bad.append(f"{k}: file has {value}, key_numbers has {n['value']}")
    print(f"ids used {len(seen)}, open placeholders {len(holes)}, problems {len(bad)}")
    for b in bad:
        print(" ", b)
    print("open:", ", ".join(sorted(holes)))
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    {"check": check}[sys.argv[1]]()
