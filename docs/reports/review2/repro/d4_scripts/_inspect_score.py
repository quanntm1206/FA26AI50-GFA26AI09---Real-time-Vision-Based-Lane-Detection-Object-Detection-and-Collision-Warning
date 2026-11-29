import json
from pathlib import Path

p = Path("/mnt/d/FA26AI71_d4/eval_d41/scores/d41_foldA_s17_maskon_remaprider-only.json")
d = json.loads(p.read_text(encoding="utf-8"))
print("keys", sorted(d.keys()))
summary = {k: d[k] for k in d if k != "per_frame"}
print(json.dumps(summary, indent=2, ensure_ascii=False)[:3000])
print("n_per_frame", len(d.get("per_frame") or []))
if d.get("per_frame"):
    print("frame0 keys", sorted(d["per_frame"][0].keys()))
    fr = d["per_frame"][0]
    for k, v in fr.items():
        if isinstance(v, list):
            print(k, "len", len(v), "sample", v[:3] if v else None)
        else:
            print(k, v)
