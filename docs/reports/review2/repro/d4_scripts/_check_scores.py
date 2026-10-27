import json
from pathlib import Path

scores = Path("/mnt/d/FA26AI71_d4/eval_d41/scores")
for p in sorted(scores.glob("*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    print(
        p.name,
        "model=", d.get("model"),
        "tp=", d.get("tp"),
        "fp=", d.get("fp"),
        "ap=", d.get("ap"),
    )

pred = Path("/mnt/d/FA26AI71_d4/eval_d41/preds/d41_foldA_s17_maskon.jsonl")
keys = set()
n = boxes = 0
for line in pred.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    o = json.loads(line)
    n += 1
    keys.update(o.get("models", {}).keys())
    boxes += sum(len(v) for v in o.get("models", {}).values())
print("pred frames", n, "boxes", boxes, "keys", keys)
