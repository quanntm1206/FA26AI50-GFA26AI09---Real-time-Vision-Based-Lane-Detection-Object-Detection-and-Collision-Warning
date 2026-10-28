"""GT3c = GT3 (eval_taskC_<fold>/merged: earlier unjudged review + 2026-10-25 review) + the 2026-10-28 blind review of the
D4-7c unjudged boxes (eval_7c_<fold>/pages/uj_7c_<fold>.html.union.jsonl + export puj7c_<fold>). Same merge as merge_ujb.py:
new ids renumbered after the old ones per frame, verdicts copied as given. Output: eval_7c_<fold>/merged_gt3c/{union.jsonl,review.json}
  python merge_7c.py A|B"""
import json, sys
from pathlib import Path

D = Path("/mnt/d/FA26AI71_d4") if Path("/mnt/d").exists() else Path(r"D:\FA26AI71_d4")
f = sys.argv[1]
OLD_U, OLD_E = D / f"eval_taskC_{f}/merged/union.jsonl", D / f"eval_taskC_{f}/merged/review.json"
NEW_U = D / f"eval_7c_{f}/pages/uj_7c_{f}.html.union.jsonl"
NEW_E = D / f"exports_7c/a73_eval_review_puj7c_{f}.json"
OUT = D / f"eval_7c_{f}/merged_gt3c"; OUT.mkdir(parents=True, exist_ok=True)

rows = {}
for line in open(OLD_U, encoding="utf-8"):
    if line.strip():
        r = json.loads(line); rows[r["frame_file"]] = r
exp = json.loads(OLD_E.read_text(encoding="utf-8")); items = exp["items"]
new_items = json.loads(NEW_E.read_text(encoding="utf-8"))["items"]
n_new = n_missing = 0
for line in open(NEW_U, encoding="utf-8"):
    if not line.strip():
        continue
    r = json.loads(line); ff = r["frame_file"]
    rv = new_items.get(ff)
    base = rows.setdefault(ff, {"frame_file": ff, "clusters": []})
    if "image_wh" in r and "image_wh" not in base:
        base["image_wh"] = r["image_wh"]
    off = len(base["clusters"])
    it = items.setdefault(ff, {"boxes": [], "van": [], "missed_n": 0, "note": "", "done": True, "uj_ids": [], "drawn": []})
    for k, c in enumerate(r["clusters"]):
        c = dict(c); c["uj_id"] = f"{ff}#{off + k}"; base["clusters"].append(c)
        if rv is None or k >= len(rv["boxes"]):
            n_missing += 1; continue
        it["boxes"].append(rv["boxes"][k]); it["van"].append(bool(rv["van"][k])); it.setdefault("uj_ids", []).append(c["uj_id"]); n_new += 1
with open(OUT / "union.jsonl", "w", encoding="utf-8") as fh:
    for r in rows.values():
        fh.write(json.dumps(r) + "\n")
exp["note"] = f"GT3c fold {f}: GT3 merged review + 2026-10-28 D4-7c blind review (puj7c_{f})"
(OUT / "review.json").write_text(json.dumps(exp, indent=1), encoding="utf-8")
print(f, "frames", len(rows), "new verdicts", n_new, "not reviewed", n_missing)
