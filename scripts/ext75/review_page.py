"""amendment 75 addendum 75e: review page for a range of the blind label page, pre-filled with another labeller's export.

The owner re-checks the clusters x75_<from>..x75_<to> that a second labeller did. The page is the fixed label page (label_blind.fix_ui,
nuisance flag F) with DATA restricted to that range, each item pre-filled with the second labeller's label / threat / note / nuisance, and
its own localStorage key, so neither the main page's progress nor the second labeller's file is touched. The export (same columns) is the
owner-reviewed labels of that range; the second labeller's original export is kept for agreement statistics.

  python scripts/ext75/review_page.py --page C:/a75_label/label.html --prefill "C:/Users/Admin/Downloads/labels HALF 2.csv" \
      --from 501 --to 984 --out C:/a75_label/review_half2.html --key label_a75_review_half2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_blind as lb  # noqa: E402

INIT_OLD = "Object.assign({label: d.label, threat: d.threat, note: d.note, group: d.group, reason: d.reason}"
INIT_NEW = "Object.assign({label: d.label, threat: d.threat, note: d.note, group: d.group, reason: d.reason, nuis: d.nuis || \"\"}"


def build(html: str, prefill: pd.DataFrame, lo: int, hi: int, key: str) -> tuple[str, int]:
    i0 = html.index("const DATA = ")
    i1 = html.index(";\n", i0)
    decl = html[i0:i1]
    data = json.loads(decl[len("const DATA = "):decl.index(", COLS = ")])
    pf = prefill.set_index("onset_id")
    keep = []
    for d in data:
        n = int(d["id"].split("_")[1])
        if lo <= n <= hi:
            if d["id"] in pf.index:
                r = pf.loc[d["id"]]
                d.update({"label": r.label, "threat": r.threat_developed, "note": r.note, "nuis": r.get("nuisance", "")})
            keep.append(d)
    cols = lb.COLS
    rows = [{"onset_id": d["id"], "clip": d["clip"], "label": "", "threat_developed": "", "note": "", "nuisance": ""} for d in keep]
    new_decl = f"const DATA = {json.dumps(keep)}, COLS = {json.dumps(cols)}, RAW = {json.dumps(rows)}, KEY = \"fcw-labels-\" + \"{key}\""
    out = lb.fix_ui(html[:i0] + new_decl + html[i1:])
    if INIT_OLD not in out:
        raise ValueError("label page init line changed; cannot pre-fill nuisance")
    out = out.replace(INIT_OLD, INIT_NEW).replace("<title>FCW onset labels</title>", f"<title>FCW review {lo}-{hi}</title>")
    out = out.replace("<h1>FCW onsets · ", f"<h1>Dò lại {lo}–{hi} (đã điền sẵn nhãn người chấm 2) · ")
    return out, len(keep)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--page", type=Path, required=True)
    ap.add_argument("--prefill", type=Path, required=True)
    ap.add_argument("--from", dest="lo", type=int, required=True)
    ap.add_argument("--to", dest="hi", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--key", required=True)
    a = ap.parse_args(argv)
    pf = pd.read_csv(a.prefill, dtype=str, keep_default_na=False)
    html, n = build(a.page.read_text(encoding="utf-8"), pf, a.lo, a.hi, a.key)
    a.out.write_text(html, encoding="utf-8")
    print(json.dumps({"items": n, "out": str(a.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
