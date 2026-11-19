"""Summarise a py-spy speedscope profile: per thread, top functions by self samples and by inclusive samples (project frames)."""
import json
import sys
from collections import Counter

d = json.load(open(sys.argv[1], encoding="utf-8"))
frames = d["shared"]["frames"]
name = lambda i: f"{frames[i]['name']} ({frames[i].get('file', '').split(chr(92))[-1].split('/')[-1]}:{frames[i].get('line', '')})"
out = {}
for p in d["profiles"]:
    tot = sum(p["weights"])
    if tot < 50:
        continue
    selfc, incl = Counter(), Counter()
    for st, w in zip(p["samples"], p["weights"]):
        if st:
            selfc[st[-1]] += w
        for i in set(st):
            incl[i] += w
    idle = sum(w for st, w in zip(p["samples"], p["weights"]) if st and any(k in frames[st[-1]]["name"].lower() for k in ("wait", "acquire", "sleep", "select", "_wait_for_tstate_lock", "get")))
    out[p["name"]] = {"samples": tot, "idle_like_share": round(idle / tot, 3),
                      "top_self": [(name(i), round(c / tot, 3)) for i, c in selfc.most_common(12)],
                      "top_inclusive_project": [(name(i), round(c / tot, 3)) for i, c in incl.most_common(80)
                                                if any(k in frames[i].get("file", "") for k in ("geodepth", "Integration_Triet_Khang", "adas_baselines", "ultralytics\\trackers", "ultralytics/trackers"))][:12]}
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
for k, v in sorted(out.items(), key=lambda kv: -kv[1]["samples"])[:8]:
    print(f"== {k} samples {v['samples']} idle~{v['idle_like_share']}")
    for n, s in v["top_self"][:6]:
        print("   self", s, n)
    for n, s in v["top_inclusive_project"][:6]:
        print("   incl", s, n)
