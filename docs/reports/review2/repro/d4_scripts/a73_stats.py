import json, collections
A = r"E:\FA26AI71_Quan\artifacts\lane\a73_drive_20261004"
rows = [json.loads(l) for l in open(A + r"\objects_v2\object_frames.jsonl", encoding="utf-8")]
c = collections.Counter((r["split"], r["source"]) for r in rows)
print("frames by split/source:", dict(sorted(c.items())))
print("sessions:", len({r["session"] for r in rows}))
h = json.load(open(A + r"\d4\human_pack_v1\folds.json", encoding="utf-8"))
print("fold class hist:", json.dumps(h["class_histogram"]))
s = json.load(open(A + r"\d4\human_pack_v1\summary.json", encoding="utf-8"))
print("human summary totals:", s["totals"], s["verdict_counts"], "proposals", s.get("proposals_added"), "drawn", s.get("drawn_added"))
