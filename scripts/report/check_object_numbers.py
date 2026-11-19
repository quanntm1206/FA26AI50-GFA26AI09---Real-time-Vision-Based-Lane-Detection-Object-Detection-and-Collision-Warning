"""Check docs/reports/object/object_numbers.json: every number must still match its source.
  python scripts/report/check_object_numbers.py                 # check the table
  python scripts/report/check_object_numbers.py --report <md>   # also check {N:id} / {N:id:fmt} placeholders
Entry: {"id","claim","value","where","file","key",...}. key = JSON path (str/int); "*" maps over all children of a
dict/list; a final "min" / "max" / "len" / "sum" / "mean" / "std" (sample, ddof 1) aggregates the values reached.
key null -> "doc_text" must be a substring of the file and contain the value as a number. value null -> missing."""
import argparse, json, math, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TABLE = REPO / "docs" / "reports" / "object" / "object_numbers.json"
ROOTS = {"git": REPO, "local_d4": Path("D:/FA26AI71_d4"), "local_quan": Path("E:/FA26AI71_Quan/artifacts"),
         "wsl_obj": Path(r"\\wsl.localhost\Ubuntu-E\home\admin_mugen\adas_object_work"),
         "vault": Path("E:/Knowledge/ResearchVault/wiki/ai-research/cv/adas")}
AGG = {"min": min, "max": max, "len": len, "sum": sum, "mean": lambda v: sum(v) / len(v),
       "std": lambda v: math.sqrt(sum((x - sum(v) / len(v)) ** 2 for x in v) / (len(v) - 1))}
PLACEHOLDER = re.compile(r"\{N:([A-Za-z0-9_]+)(?::[^}]*)?\}")
NUMBER = re.compile(r"[-+\u2212]?\d[\d,]*(?:\.\d+)?")
GROUPED = re.compile(r"(?<![\d.])\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?![\d.])")


def walk(doc, path):
    """Follow path; returns a single value, or a list when "*" was used."""
    for i, k in enumerate(path):
        if k == "*":
            kids = doc.values() if isinstance(doc, dict) else doc
            return [walk(c, path[i + 1:]) for c in kids]
        doc = doc[k]
    return doc


def resolve(n):
    """Return the value found at the entry's source (raises on a broken path)."""
    src = ROOTS[n["where"]] / n["file"]
    if n.get("key") is None:
        text = src.read_text(encoding="utf-8")
        line = n["doc_text"]
        if line not in text:
            raise ValueError(f"doc_text not found in {n['file']}")
        nums = [float(x.replace(",", "").replace("\u2212", "-")) for x in NUMBER.findall(line)]
        nums += [float(re.sub(r"\D", "", x)) for x in GROUPED.findall(line)]  # "4 301" = 4301 (space-grouped)
        hit = [x for x in nums if close(abs(x), abs(n["value"]))]
        if not hit:
            raise ValueError(f"value {n['value']} not in doc_text {nums}")
        return n["value"]
    key, doc = list(n["key"]), json.loads(src.read_text(encoding="utf-8"))
    try:  # a real key named like a pseudo-key ("mean", "min") wins
        return walk(doc, key)
    except (KeyError, IndexError, TypeError):
        if not key or key[-1] not in AGG:
            raise
    value = walk(doc, key[:-1])
    vals = list(value.values()) if isinstance(value, dict) else value
    return AGG[key[-1]](vals)


def close(a, b):
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or isinstance(a, bool):
        return a == b
    tol = 1e-3 * abs(b) if abs(b) > 10 else 5e-4
    return abs(a - b) <= tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(TABLE))
    ap.add_argument("--report", action="append", default=[], help="report source(s) with {N:id} placeholders")
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")  # Windows cp1252 console vs Vietnamese paths
    rows = json.loads(Path(args.table).read_text(encoding="utf-8"))
    ids = [r["id"] for r in rows]
    problems, missing, ok = [], [], 0
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"duplicate id {dup}")
    for n in rows:
        if n.get("value") is None:
            missing.append(f"{n['id']}: {n.get('provenance', '')}")
            continue
        if n.get("where") not in ROOTS:
            problems.append(f"{n['id']}: unknown where {n.get('where')}")
            continue
        try:
            found = resolve(n)
        except (OSError, KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as e:
            problems.append(f"{n['id']}: cannot resolve ({type(e).__name__}: {e})")
            continue
        if close(found, n["value"]):
            ok += 1
        else:
            problems.append(f"{n['id']}: source has {found}, table has {n['value']}")
    known = set(ids)
    for md in args.report:
        used = set(PLACEHOLDER.findall(Path(md).read_text(encoding="utf-8")))
        problems += [f"{Path(md).name}: unknown id {u}" for u in sorted(used - known)]
        print(f"{Path(md).name}: placeholders {len(used)}, unknown {len(used - known)}")
    print(f"ids {len(rows)}, ok {ok}, missing {len(missing)}, problems {len(problems)}")
    for m in missing:
        print("  missing:", m)
    for p in problems:
        print("  problem:", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
