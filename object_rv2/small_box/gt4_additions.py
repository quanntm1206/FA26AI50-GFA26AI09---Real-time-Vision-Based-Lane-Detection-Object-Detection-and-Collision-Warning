"""Who are the truths GT4 added on top of GT3c? Candidates were mined at conf >= 0.15 but models are scored at conf >= 0.25, so an
added object can be real and still unreachable. Reports added objects by best member confidence, height and class, and how many
have a member the scorer can count (conf >= 0.25). Windows or WSL.
  python gt4_additions.py --out D:/FA26AI71_d4/small_box/gt4_additions_v1.json"""
import argparse, json, os
from collections import Counter
from pathlib import Path

D = Path(r"D:\FA26AI71_d4") if os.name == "nt" else Path("/mnt/d/FA26AI71_d4")
SEVEN = {"pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle"}
HB = [(0, 16), (16, 25), (25, 48), (48, 1e9)]


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for f in "AB":
        old = {r["frame_file"]: len(r.get("clusters") or []) for r in jl(D / f"eval_7c_{f}/merged_gt3c/union.jsonl")}
        rev = json.loads((D / f"d5/gt4/{f}/review.json").read_text(encoding="utf-8"))["items"]
        verdicts, c = Counter(), Counter()
        for row in jl(D / f"d5/gt4/{f}/union.jsonl"):
            ff = row["frame_file"]
            entry = rev.get(ff) or {}
            ids = dict(zip(entry.get("uj_ids") or [], entry.get("boxes") or []))
            for cl in (row.get("clusters") or [])[old.get(ff, 0):]:
                v = ids.get(cl["uj_id"])
                verdicts[(v or "none").split(":")[0]] += 1
                if v is None or v in ("false_positive", "duplicate"):
                    continue
                true = v.split(":")[1] if v.startswith("wrong_class") else cl["label"]
                mem = list(cl["members"].values())
                conf = max(m["confidence"] for m in mem)
                right = [m for m in mem if m["label"] == true and m["confidence"] >= 0.25]
                h = cl["xyxy"][3] - cl["xyxy"][1]
                c["objects"] += 1
                c["seven" if true in SEVEN else "other_class"] += 1
                c["kind:" + v.split(":")[0]] += 1
                c[f"true:{true}"] += 1
                c["conf<0.25" if conf < 0.25 else "conf>=0.25"] += 1
                c["reachable_same_label_conf>=0.25" if right else "unreachable"] += 1
                c["h:" + next(f"{x}-{y if y < 1e9 else 'inf'}" for x, y in HB if x <= h < y)] += 1
                c["members:" + ("1" if len(mem) == 1 else "2+")] += 1
        out[f] = {"verdicts": dict(verdicts), "added": dict(sorted(c.items()))}
        print(f, json.dumps(out[f]))
    Path(a.out).write_text(json.dumps({"note": __doc__, "folds": out}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
