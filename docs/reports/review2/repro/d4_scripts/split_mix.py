import json, collections
rows = [json.loads(l) for l in open("/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004/objects_v2/object_frames.jsonl")]
print("keys:", sorted(rows[0].keys()))
by = collections.defaultdict(collections.Counter)
for r in rows:
    by[(r.get("source"), r.get("session"))][r.get("split")] += 1
mix = collections.Counter()
for (src, s), c in by.items():
    mix[(src, tuple(sorted(c)))] += 1
for k, v in sorted(mix.items(), key=str): print(k, v)
d = [r for r in rows if r.get("source") != "A73"][:2]
print(d)
