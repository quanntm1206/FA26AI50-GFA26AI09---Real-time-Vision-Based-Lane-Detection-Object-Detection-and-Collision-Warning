"""Check every [src: ...] tag and {{...}} placeholder in the capstone drafts.

Usage: python check_sources.py [--quiet]

For each tag `[src: <path>#<locator>]` in capstone_drafts/*.md (recursive, excluding frag/ and WRITING_BRIEF.md):
  - the path must exist (file or directory; ';'-separated multiple paths allowed, '{a,b}' brace lists expanded);
  - for a .json file with a locator: the dotted key path must resolve (list indices allowed, e.g. a.b.0.c); if the dotted path
    does not resolve but the first key exists, it is reported as PARTIAL (key exists, sub-path not resolved);
  - for a text file with a locator `L<n>` or `L<n>-L<m>`: the file must have at least that many lines.
Placeholders: the set of `{{TOKEN` prefixes (regex {{[A-Z0-9_:]*) found in the drafts must equal the set listed in placeholders.md.
Exit status 1 when any path is missing or a JSON key is missing or the placeholder sets differ.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TAG = re.compile(r"\[src:\s*([^\]]+)\]")
PH = re.compile(r"\{\{[A-Z0-9_:]*")
SKIP_DIRS = {"frag", "charts"}
SKIP_FILES = {"WRITING_BRIEF.md", "placeholders.md"}


def draft_files() -> list[Path]:
    out = []
    for p in sorted(ROOT.rglob("*.md")):
        rel = p.relative_to(ROOT)
        if rel.parts[0] in SKIP_DIRS or p.name in SKIP_FILES:
            continue
        out.append(p)
    return out


def expand(path: str) -> list[str]:
    m = re.search(r"\{([^{}]+)\}", path)
    if not m:
        return [path]
    res = []
    for alt in m.group(1).split(","):
        res.extend(expand(path[: m.start()] + alt.strip() + path[m.end():]))
    return res


def resolve_json(obj, keypath: str):
    cur = obj
    for part in [k for k in keypath.split(".") if k != ""]:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return False
    return True


_json_cache: dict[str, object] = {}

REPO = ROOT.parents[3]            # .../docs/reports/final/capstone_drafts -> repository root


def resolve_repo(p: str) -> Path:
    """A tag path is taken as given, else relative to the repository root, else as a file name under docs/reports/app (protocol)."""
    fp = Path(p)
    if fp.exists():
        return fp
    for cand in (REPO / p, REPO / "docs/reports/app" / p):
        if cand.exists():
            return cand
    return fp



def check_one(spec: str) -> tuple[str, str]:
    """Return (status, detail). status in OK, PARTIAL, MISSING_PATH, MISSING_KEY, BAD_LINE."""
    spec = spec.strip()
    path, _, loc = spec.partition("#")
    path = path.strip().strip("`")
    loc = loc.strip()
    worst = "OK"
    details = []
    for single in [s.strip() for s in path.split(";") if s.strip()]:
        for p in expand(single):
            if p.startswith('offrepo:'):
                continue                         # SPEC.md 3.6: file outside the repository, listed in Appendix B
            fp = resolve_repo(p)
            cl = re.match(r"^(.*\.\w+):(\d+)(?:-(\d+))?$", p)
            if not fp.exists() and cl and resolve_repo(cl.group(1)).exists():
                # code citation file:line or file:start-end
                need = int(cl.group(3) or cl.group(2))
                with open(resolve_repo(cl.group(1)), encoding="utf-8", errors="replace") as fh:
                    n = sum(1 for _ in fh)
                if n < need:
                    return "BAD_LINE", f"{cl.group(1)} has {n} lines < {need}"
                continue
            if not fp.exists():
                return "MISSING_PATH", p
            if not loc or fp.is_dir():
                continue
            if fp.suffix.lower() == ".json":
                if p not in _json_cache:
                    try:
                        _json_cache[p] = json.loads(fp.read_text(encoding="utf-8-sig"))
                    except Exception as exc:  # unreadable JSON is reported, not ignored
                        return "MISSING_KEY", f"{p} unreadable: {exc}"
                obj = _json_cache[p]
                keypath = loc.split()[0].rstrip(",;")
                if resolve_json(obj, keypath):
                    continue
                first = keypath.split(".")[0]
                if isinstance(obj, dict) and first in obj:
                    worst = "PARTIAL"
                    details.append(f"{p}#{keypath} (first key ok)")
                else:
                    return "MISSING_KEY", f"{p}#{keypath}"
            else:
                m = re.match(r"L(\d+)(?:\s*-\s*L?(\d+))?", loc)
                if m:
                    need = int(m.group(2) or m.group(1))
                    try:
                        n = sum(1 for _ in fp.open(encoding="utf-8", errors="replace"))
                    except OSError:
                        n = 0
                    if n < need:
                        return "BAD_LINE", f"{p} has {n} lines < {need}"
    return worst, "; ".join(details)


def main() -> int:
    quiet = "--quiet" in sys.argv
    counts: dict[str, int] = {}
    problems = []
    found_ph: set[str] = set()
    n_tags = 0
    for f in draft_files():
        text = f.read_text(encoding="utf-8")
        found_ph.update(PH.findall(text))
        for m in TAG.finditer(text):
            n_tags += 1
            status, detail = check_one(m.group(1))
            counts[status] = counts.get(status, 0) + 1
            if status != "OK":
                line = text.count("\n", 0, m.start()) + 1
                problems.append(f"{status:12s} {f.relative_to(ROOT)}:{line}  {detail}")
    listed: set[str] = set()
    phf = ROOT / "placeholders.md"
    if phf.exists():
        listed = set(PH.findall(phf.read_text(encoding="utf-8")))
    only_drafts = sorted(found_ph - listed)
    only_list = sorted(listed - found_ph)
    print(f"files={len(draft_files())} tags={n_tags} " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if not quiet:
        for p in problems:
            print(p)
    print(f"placeholders in drafts={len(found_ph)} listed={len(listed)} "
          f"missing_from_list={only_drafts} listed_but_unused={only_list}")
    bad = counts.get("MISSING_PATH", 0) + counts.get("MISSING_KEY", 0) + counts.get("BAD_LINE", 0)
    return 1 if bad or only_drafts or only_list else 0


if __name__ == "__main__":
    raise SystemExit(main())
