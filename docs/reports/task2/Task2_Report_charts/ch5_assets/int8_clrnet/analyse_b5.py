"""B5 analysis (b5_protocol_v1.json): per-run p50/p95 of lane_clrnet.infer_ms (protocol text says clrnet_infer_ms; the app field is infer_ms) over items 31..330, paired fp32/int8 ratio, lane-count agreement."""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent / "runs"
runs = sorted(D.iterdir(), key=lambda p: int(p.name.split("_")[0][3:]))
rows, lanes = [], {}
for r in runs:
    d = json.loads((r / "results.json").read_text(encoding="utf-8"))
    prec = r.name.split("_")[1]
    model = [m["sha256"][:8] for m in d["header"]["models"] if m["name"] == "lane_clrnet"]
    it = d["items"][30:]
    ms = np.array([x["lane_clrnet"]["infer_ms"] for x in it if x.get("lane_clrnet")], float)
    rows.append({"run": r.name, "precision": prec, "model_sha8": model[0] if model else None, "n": len(ms),
                 "p50_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
                 "max_thermal": max(x.get("thermal_status", 0) for x in it), "battery_temp_c_max": max(x.get("battery_temp_c", 0) for x in it)})
    lanes.setdefault(prec, [len(x["lane_clrnet"]["lanes"]) for x in d["items"]])
pairs = [rows[i]["p50_ms"] / rows[i + 1]["p50_ms"] for i in range(0, len(rows) - 1, 2)
         if rows[i]["precision"] == "fp32" and rows[i + 1]["precision"] == "int8"]
agree = float(np.mean([a == b for a, b in zip(lanes.get("fp32", []), lanes.get("int8", []))])) if "int8" in lanes else None
doc = {"schema": "int8-clrnet-a73-latency-v1", "runs": rows, "speedup_pairs": pairs,
       "speedup_median": float(np.median(pairs)) if pairs else None, "speedup_min": min(pairs) if pairs else None, "speedup_max": max(pairs) if pairs else None,
       "gate_1.5x_median": (float(np.median(pairs)) >= 1.5) if pairs else None, "lane_count_agreement_int8_vs_fp32": agree}
(D.parent / "b5_a73_latency_v1.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
print(json.dumps(doc, indent=1))

