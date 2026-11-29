"""Rename models.d4 -> models.d41 inside d41_* pred jsonl (matches classify_stem)."""
from __future__ import annotations

import json
from pathlib import Path

PREDS = Path("/mnt/d/FA26AI71_d4/eval_d41/preds")
STEMS = (
    "d41_foldA_s17_maskon",
    "d41_foldA_s29_maskon",
    "d41_foldA_s43_maskon",
)


def fix_one(stem: str) -> dict:
    path = PREDS / ("%s.jsonl" % stem)
    old = PREDS / ("%s.jsonl_old_d4key" % stem)
    if old.exists():
        raise SystemExit("already archived %s" % old)
    lines_out = []
    n = switched = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        n += 1
        doc = json.loads(line)
        models = doc.get("models") or {}
        if "d41" in models and "d4" not in models:
            lines_out.append(json.dumps(doc, ensure_ascii=False))
            continue
        if "d4" not in models:
            raise SystemExit("%s frame missing models.d4: %s" % (stem, doc.get("frame_file")))
        models["d41"] = models.pop("d4")
        doc["models"] = models
        switched += 1
        lines_out.append(json.dumps(doc, ensure_ascii=False))
    path.replace(old)
    path.write_text("\n".join(lines_out) + "\n", encoding="utf-8", newline="\n")
    return {"stem": stem, "frames": n, "switched": switched, "old": str(old)}


def main() -> int:
    for stem in STEMS:
        print(json.dumps(fix_one(stem), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
