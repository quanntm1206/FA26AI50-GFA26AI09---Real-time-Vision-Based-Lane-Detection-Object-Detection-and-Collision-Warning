import json
from pathlib import Path
p = Path(r"E:\wt_d4\Phân chia\Integration_Triet_Khang\docker\d4-train\jobs.json")
d = json.loads(p.read_text(encoding="utf-8"))
ids = {j["id"] for j in d["jobs"]}
base = next(j for j in d["jobs"] if j["id"] == "d41_foldA_s17_maskon")
added = 0
for s in (17, 29, 43):
    jid = f"d4h_foldA_s{s}_honly"
    if jid in ids:
        continue
    j = json.loads(json.dumps(base)); j["id"] = jid
    j["recipe"].update(seed=s, s_repeat=0, ignore_mask=False)
    j["note"] = "R9 ablation: human labels only (no silver), otherwise identical to d41 mask-on recipe"
    d["jobs"].append(j); added += 1
p.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
print("added", added)
