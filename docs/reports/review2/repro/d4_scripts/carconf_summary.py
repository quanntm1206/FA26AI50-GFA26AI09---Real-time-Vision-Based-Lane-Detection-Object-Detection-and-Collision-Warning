"""Summarise the car-confidence policy runs: overall + car-class TP/FP/FN/unjudged, AP, precision bounds."""
import json
from pathlib import Path
B = Path(r"D:\FA26AI71_d4\eval_carconf")
for t in ("0.25", "0.15", "0.10"):
    print(f"== car >= {t}, others >= 0.25")
    for f in sorted((B / f"t{t}" / "scores").glob("*.json")):
        name = f.stem
        if ("d1_rfs" in name and not name.endswith("_remapon")) or ("d41" in name and not name.endswith("rider-only")):
            continue
        s = json.loads(f.read_text())
        pc = (s.get("per_class") or {}).get("car", {})
        uj = s.get("unjudged", 0)
        print(f"  {name:42s} AP={s.get('ap', 0):.4f} P={s.get('precision', 0):.3f} "
              f"[{s.get('precision_unjudged_all_fp', 0):.3f},{s.get('precision_unjudged_all_tp', 0):.3f}] "
              f"R={s.get('recall', 0):.3f} unjudged={uj} | car {json.dumps({k: pc.get(k) for k in ('tp', 'fp', 'fn', 'unjudged', 'ap') if k in pc})}")
