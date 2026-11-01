"""W1 / D5 step 3: GT4 = GT3c (eval_7c_<fold>/merged_gt3c) + the agent (Claude) verdicts on the never-reviewed candidate
clusters (candidates_v1.jsonl, sheets_v1/index.json, agent_verdicts_v1.jsonl). Same merge as merge_7c.py: the new clusters are
appended per frame after the old ones (uj_id renumbered), verdicts copied as given (a73_eval_review semantics: correct /
wrong_class:<c> = object of class c, false_positive / duplicate = not a new object), van = False.
  --sure-only  keeps only verdicts with unsure = false (sensitivity variant GT4s; unsure clusters stay unjudged)
Output: <out>/<fold>/{union.jsonl, review.json} + <out>/merge_stats.json
  python merge_gt4.py --out D:/FA26AI71_d4/d5/gt4 [--sure-only]
W2 round: --base D:/FA26AI71_d4/d5/gt4 appends to that ground truth instead of GT3c, with --cand, --index, --verdicts of the round and
--source d5_agent_w2. --sure-only with --base d5/gt4s gives GT4w2s."""
import argparse, json, os
from collections import Counter
from pathlib import Path

D = Path(r"D:\FA26AI71_d4") if os.name == "nt" else Path("/mnt/d/FA26AI71_d4")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand", type=Path, default=D / "d5/candidates_v1.jsonl")
    ap.add_argument("--index", type=Path, default=D / "d5/sheets_v1/index.json")
    ap.add_argument("--verdicts", type=Path, default=D / "d5/agent_verdicts_v1.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, help="dir with <fold>/{union.jsonl,review.json}; default eval_7c_<fold>/merged_gt3c")
    ap.add_argument("--source", default="d5_agent_v1")
    ap.add_argument("--sure-only", action="store_true")
    a = ap.parse_args()
    cand = {}
    for line in open(a.cand, encoding="utf-8"):
        if line.strip():
            r = json.loads(line); cand[r["frame_file"]] = r
    index = json.loads(a.index.read_text(encoding="utf-8"))
    verdict = {}
    for line in open(a.verdicts, encoding="utf-8-sig"):
        if line.strip():
            v = json.loads(line)
            if v["tile"] in verdict:
                raise SystemExit("duplicate tile " + v["tile"])
            verdict[v["tile"]] = v
    if set(verdict) != set(index):
        raise SystemExit("verdicts do not cover the index exactly: %d vs %d" % (len(verdict), len(index)))
    by_frame = {}
    for tid, t in index.items():
        by_frame.setdefault(t["frame_file"], []).append((t["cluster"], tid))
    stats = {"sure_only": a.sure_only, "folds": {}}
    for f in "AB":
        rows = {}
        base_dir = a.base / f if a.base else D / f"eval_7c_{f}/merged_gt3c"
        for line in open(base_dir / "union.jsonl", encoding="utf-8"):
            if line.strip():
                r = json.loads(line); rows[r["frame_file"]] = r
        exp = json.loads((base_dir / "review.json").read_text(encoding="utf-8"))
        items = exp["items"]
        c = Counter()
        for ff, lst in sorted(by_frame.items()):
            if cand[ff]["fold"] != f:
                continue
            base = rows.setdefault(ff, {"frame_file": ff, "clusters": []})
            it = items.setdefault(ff, {"boxes": [], "van": [], "missed_n": 0, "note": "", "done": True, "uj_ids": [], "drawn": []})
            for k, tid in sorted(lst):
                v = verdict[tid]
                if a.sure_only and v["unsure"]:
                    c["skipped_unsure"] += 1; continue
                cl = cand[ff]["clusters"][k]
                uj = f"{ff}#{len(base['clusters'])}"
                base["clusters"].append({"uj_id": uj, "label": cl["label"], "xyxy": cl["xyxy"], "members": cl["members"],
                                         "source": a.source, "tile": tid})
                it["boxes"].append(v["verdict"]); it["van"].append(False); it.setdefault("uj_ids", []).append(uj)
                c[v["verdict"].split(":")[0]] += 1
        out = a.out / f; out.mkdir(parents=True, exist_ok=True)
        with open(out / "union.jsonl", "w", encoding="utf-8") as fh:
            for r in rows.values():
                fh.write(json.dumps(r) + "\n")
        exp["note"] = f"{a.base.name if a.base else 'GT3c'} fold {f} + agent verdicts{' sure-only' if a.sure_only else ''} ({a.cand.name}, {a.verdicts.name})"
        (out / "review.json").write_text(json.dumps(exp, indent=1), encoding="utf-8")
        stats["folds"][f] = {"frames": len(rows), **dict(c)}
    (a.out / "merge_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
