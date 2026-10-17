"""Build a blind annotation pack from onsets + tile images."""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onsets", type=Path, required=True)
    ap.add_argument("--tiles", type=Path, required=True, help="directory of tile images")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--llm-labels", type=Path, default=None, help="optional; kept ONLY in private map")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    onsets = json.loads(a.onsets.read_text(encoding="utf-8"))
    if isinstance(onsets, dict) and "onsets" in onsets:
        rows = onsets["onsets"]
    elif isinstance(onsets, list):
        rows = onsets
    else:
        raise SystemExit("unsupported onsets schema")
    llm = {}
    if a.llm_labels and a.llm_labels.exists():
        lab = json.loads(a.llm_labels.read_text(encoding="utf-8"))
        # best-effort index by onset id / t_s
        if isinstance(lab, dict):
            llm = lab
        elif isinstance(lab, list):
            for item in lab:
                key = str(item.get("onset_id") or item.get("id") or item.get("t_s"))
                llm[key] = item

    rng = random.Random(a.seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    blind_dir = a.out / "tiles_blind"
    blind_dir.mkdir(parents=True)
    index_rows = []
    private_map = []
    for i, src_i in enumerate(order):
        src = rows[src_i]
        clip_id = f"C{i:04d}"
        # try locate tile by common keys
        tile_name = src.get("tile") or src.get("tile_file") or src.get("image") or src.get("frame_file")
        src_tile = None
        if tile_name:
            cand = a.tiles / Path(tile_name).name
            if cand.exists():
                src_tile = cand
        if src_tile is None:
            # leave placeholder entry
            dest_name = f"{clip_id}.MISSING.txt"
            (blind_dir / dest_name).write_text("tile not found; replace when Drive tiles arrive\n", encoding="utf-8")
        else:
            dest_name = f"{clip_id}{src_tile.suffix.lower()}"
            shutil.copy2(src_tile, blind_dir / dest_name)
        index_rows.append({"clip_id": clip_id, "file": dest_name})
        key = str(src.get("onset_id") or src.get("id") or src.get("t_s") or src_i)
        private_map.append({
            "clip_id": clip_id,
            "source_index": src_i,
            "source": src,
            "llm_label": llm.get(key),
        })
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "blind_index.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "file"])
        w.writeheader()
        w.writerows(index_rows)
    # human template
    with (a.out / "labels_human.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "label", "category", "notes"])
        w.writeheader()
        for r in index_rows:
            w.writerow({"clip_id": r["clip_id"], "label": "", "category": "", "notes": ""})
    (a.out / "blind_map_PRIVATE.json").write_text(json.dumps(private_map, indent=2), encoding="utf-8")
    print(json.dumps({"n": len(index_rows), "out": str(a.out)}, indent=2))


if __name__ == "__main__":
    main()
