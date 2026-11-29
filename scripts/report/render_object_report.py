"""Render docs/reports/object/FA26AI71_Object_Report.src.md -> FA26AI71_Object_Report.md: every {N:id} or {N:id:fmt} is replaced by the
value from object_numbers.json (fmt = a Python format spec such as .3f / +.4f / .1f, or `pct` for a percentage with one decimal), and
Appendix A (id -> value -> source) is appended. Ids with value null render as `n/a` and are listed in Appendix A as missing.
Run check_object_numbers.py first.
  python scripts/report/render_object_report.py"""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
D = REPO / "docs" / "reports" / "object"
SRC, OUT, NUMBERS = D / "FA26AI71_Object_Report.src.md", D / "FA26AI71_Object_Report.md", D / "object_numbers.json"
PH = re.compile(r"\{N:([A-Za-z0-9_]+)(?::([^}]+))?\}")


def fmt(v, spec):
    if v is None:
        return "n/a"
    if spec == "pct":
        return f"{100 * v:.1f} %"
    if spec:
        return format(v, spec)
    if isinstance(v, int) or float(v).is_integer():
        return str(int(v))
    return f"{v:.4f}" if abs(v) < 1 else f"{v:.2f}"


def main():
    nums = {n["id"]: n for n in json.loads(NUMBERS.read_text(encoding="utf-8"))}
    text = SRC.read_text(encoding="utf-8")
    used = []

    def sub(m):
        i, spec = m.group(1), m.group(2)
        if i not in nums:
            raise SystemExit(f"unknown id {i}")
        used.append(i)
        return fmt(nums[i]["value"], spec)

    body = PH.sub(sub, text)
    rows = ["", "## Appendix A — Number sources", "",
            "Every number above comes from this table (`docs/reports/object/object_numbers.json`), checked against its source by "
            "`scripts/report/check_object_numbers.py`. Roots: `git` = this repository, `local_d4` = `D:\\FA26AI71_d4`, "
            "`wsl_obj` = WSL `~/adas_object_work`, `local_quan` = `E:\\FA26AI71_Quan\\artifacts`, `vault` = research vault "
            "`wiki/ai-research/cv/adas`. Local roots are not in git; see `docs/ARTIFACTS.md` and `DATA_LOCATIONS.md`.", "",
            "| id | value | metric | source |", "|---|---|---|---|"]
    for i in dict.fromkeys(used):
        n = nums[i]
        src = f"`{n['where']}:{n['file']}`" + (f" key `{'/'.join(map(str, n['key']))}`" if n.get("key") else " (doc line)")
        rows.append(f"| `{i}` | {fmt(n['value'], None)} | {n['claim']} | {src} |")
    missing = [i for i in dict.fromkeys(used) if nums[i]["value"] is None]
    if missing:
        rows += ["", "Not found in any result file (reported as gaps, not estimated): " + ", ".join(f"`{i}`" for i in missing)]
    OUT.write_text(body.rstrip() + "\n" + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(f"rendered {OUT.name}: {len(set(used))} ids, {len(missing)} missing")


if __name__ == "__main__":
    main()
