"""Merge the earlier unjudged review of a fold (D4 page: union + export) with the 2026-10-25 review of the D1-seed /
control page (pages_base union + user export pujb_<fold>). New ids are renumbered after the old ones per frame so ids
never collide; verdicts are copied as given (no assumption). Output: eval_taskC_<fold>/merged/{union.jsonl,review.json}
  python merge_ujb.py A|B"""
import json, sys
from pathlib import Path

D = Path("/mnt/d/FA26AI71_d4") if Path("/mnt/d").exists() else Path(r"D:\FA26AI71_d4")
f = sys.argv[1]
OLD = {"A": (D / "eval_d4_foldA/pages/unjudged_A.html.union.jsonl", D / "eval_d4_final_A/exports/a73_eval_review_puj_A.json"),
       "B": (D / "eval_d4_c025_auto/pages/unjudged_B.html.union.jsonl", D / "eval_d4_c025_auto/exports/a73_eval_review_puj_B.json")}[f]
NEW_U = D / f"eval_taskC_{f}/pages_base/uj_base_{f}.html.union.jsonl"
NEW_E = D / f"exports_ujb/a73_eval_review_pujb_{f}.json"
OUT = D / f"eval_taskC_{f}/merged"; OUT.mkdir(parents=True, exist_ok=True)

rows = {}
for line in open(OLD[0], encoding="utf-8"):
    if line.strip():
        r = json.loads(line); rows[r["frame_file"]] = r
exp = json.loads(OLD[1].read_text(encoding="utf-8")); items = exp["items"]
new_items = json.loads(NEW_E.read_text(encoding="utf-8"))["items"]
n_new = n_missing = 0
for line in open(NEW_U, encoding="utf-8"):
    if not line.strip():
        continue
    r = json.loads(line); ff = r["frame_file"]
    rv = new_items.get(ff)
    base = rows.setdefault(ff, {"frame_file": ff, "clusters": []})
    for k in ("image_wh",):
        if k in r and k not in base:
            base[k] = r[k]
    off = len(base["clusters"])
    it = items.setdefault(ff, {"boxes": [], "van": [], "missed_n": 0, "note": "", "done": True, "uj_ids": [], "drawn": []})
    for k, c in enumerate(r["clusters"]):
        c = dict(c); c["uj_id"] = f"{ff}#{off + k}"; base["clusters"].append(c)
        if rv is None or k >= len(rv["boxes"]):
            n_missing += 1; continue          # not reviewed -> stays unjudged
        it["boxes"].append(rv["boxes"][k]); it["van"].append(bool(rv["van"][k])); it["uj_ids"].append(c["uj_id"]); n_new += 1
with open(OUT / "union.jsonl", "w", encoding="utf-8") as fh:
    for r in rows.values():
        fh.write(json.dumps(r) + "\n")
exp["note"] = f"merged: old fold-{f} unjudged review + 2026-10-25 D1-seed/control review (pujb_{f})"
(OUT / "review.json").write_text(json.dumps(exp, indent=1), encoding="utf-8")
print(f, "frames", len(rows), "new verdicts", n_new, "not reviewed", n_missing)
