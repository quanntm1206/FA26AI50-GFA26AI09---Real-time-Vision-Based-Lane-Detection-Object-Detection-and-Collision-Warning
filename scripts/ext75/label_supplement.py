"""amendment 75: supplementary blind batch for onsets that appeared after the main page was built (e.g. the last phone run of 74).

New unlabelled onsets of the given systems that are not within 1.0 s of a cluster already on the main page (private map) form batch 2
(ids y75_0001..., same clip style, same IVBSS columns), written to its own folder with its own private map; score_all reads both maps.

  python scripts/ext75/label_supplement.py --system PHONE_OURS=/mnt/f/a75_runs/_filled/PHONE_OURS --main-map /mnt/e/week_runs/a75/label_map_private.csv \
      --out /mnt/c/a75_label_b2 --private /mnt/e/week_runs/a75/label_map_private_b2.csv
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_blind as lb  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--system", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--main-map", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--private", type=Path, required=True)
    a = ap.parse_args(argv)
    labels = lb.le.load_labels(lb.st.LABELS)
    main = pd.read_csv(a.main_map)
    items = []
    for spec in a.system:
        name, d = spec.split("=", 1)
        for it in lb.unlabelled(name, Path(d), labels):
            m = main[(main.segment.astype(str) == it["segment"]) & ((main.t_s - it["t_s"]).abs() <= lb.MERGE_S)]
            if m.empty:
                items.append(it)
            else:                                    # already on the main page: record this system on that cluster
                main.loc[m.index[0], "systems"] = ";".join(sorted(set(str(main.loc[m.index[0], "systems"]).split(";")) | {name}))
    main.to_csv(a.main_map, index=False)
    cl = lb.cluster(items)
    random.Random(lb.SEED + 1).shuffle(cl)
    (a.out / "clips").mkdir(parents=True, exist_ok=True)
    data, rows, priv = [], [], []
    for i, c in enumerate(cl, 1):
        oid, clip = f"y75_{i:04d}", f"clips/y75_{i:04d}.mp4"
        if not (a.out / clip).is_file():
            lb.cut_clip(c["segment"], c["t_s"], c["box"], a.out / clip)
        data.append({"id": oid, "clip": clip, "seg": "", "t": "", "mark": round(min(lb.PRE, c["t_s"]), 2), "label": "", "threat": "", "note": "",
                     "group": "", "reason": "", "relabel": False})
        rows.append({"onset_id": oid, "clip": clip, "label": "", "threat_developed": "", "note": ""})
        priv.append({"onset_id": oid, "segment": c["segment"], "t_s": round(c["t_s"], 3), "systems": ";".join(sorted(c["systems"]))})
    pd.DataFrame(rows, columns=lb.COLS).to_csv(a.out / "labels.csv", index=False)
    pd.DataFrame(priv, columns=["onset_id", "segment", "t_s", "systems"]).to_csv(a.private, index=False)
    (a.out / "label.html").write_text(lb.page(data, rows).replace('"label_a75"', '"label_a75_b2"'), encoding="utf-8")
    print(json.dumps({"new_onsets": len(items), "clusters": len(cl)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
