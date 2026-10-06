"""Human review tool for the BDD vehicle-type SILVER labels (AI-annotated, not yet verified).

Subcommands:
  html   -- stratified sample of labelled crops -> self-contained HTML reviewer (Export JSON)
  merge  -- compare human_review.json to silver_labels.json -> silver_review_v1.json (never mutates silver)

Usage:
  python review_silver_labels.py html --silver <dir> [--n 50] [--seed 17] --out <file.html>
  python review_silver_labels.py merge --silver <dir> --review <human_review.json> --out <silver_review_v1.json>
"""
from __future__ import annotations

import argparse
import base64
import json
import random
from collections import defaultdict
from pathlib import Path


CAR_CLASSES = ("low", "tall", "pickup", "minibus_van")
TRUCK_CLASSES = ("articulated_truck", "pickup", "single_unit_truck", "work_van")


def sample_ids(labels: dict, n: int, seed: int) -> list[str]:
    """Deterministic stratified sample of n crop ids with non-null AI labels.

    Split n between car/truck by labelled counts (at least 1 each if available).
    Inside each detector class, round-robin over sorted tod groups after
    Random(seed) shuffle of each group.
    """
    labelled = {cid: rec for cid, rec in labels.items() if rec.get("label") is not None}
    by_det: dict[str, list[str]] = {"car": [], "truck": []}
    for cid, rec in labelled.items():
        det = rec["detector_class"]
        if det in by_det:
            by_det[det].append(cid)
    n_car_lab, n_truck_lab = len(by_det["car"]), len(by_det["truck"])
    total = n_car_lab + n_truck_lab
    if total == 0 or n <= 0:
        return []
    if n_car_lab and n_truck_lab:
        n_car = max(1, round(n * n_car_lab / total))
        n_truck = n - n_car
        if n_truck < 1:
            n_truck, n_car = 1, n - 1
        n_car, n_truck = min(n_car, n_car_lab), min(n_truck, n_truck_lab)
        leftover = n - (n_car + n_truck)
        if leftover > 0:
            give_car = min(leftover, n_car_lab - n_car)
            n_car += give_car
            leftover -= give_car
            n_truck += min(leftover, n_truck_lab - n_truck)
    elif n_car_lab:
        n_car, n_truck = min(n, n_car_lab), 0
    else:
        n_car, n_truck = 0, min(n, n_truck_lab)

    rng = random.Random(seed)
    out: list[str] = []
    for det, k in (("car", n_car), ("truck", n_truck)):
        if k <= 0:
            continue
        by_tod: dict[str, list[str]] = defaultdict(list)
        for cid in by_det[det]:
            by_tod[labels[cid]["tod"]].append(cid)
        groups = []
        for tod in sorted(by_tod):
            g = by_tod[tod]
            rng.shuffle(g)
            groups.append(g)
        ptrs = [0] * len(groups)
        picked = 0
        while picked < k:
            progressed = False
            for gi, g in enumerate(groups):
                if ptrs[gi] < len(g):
                    out.append(g[ptrs[gi]])
                    ptrs[gi] += 1
                    picked += 1
                    progressed = True
                    if picked >= k:
                        break
            if not progressed:
                break
    return out


def agreement(ai: dict[str, str], human: dict[str, str]) -> dict:
    """Compare human labels to AI labels; human value 'unsure' is excluded from agreement."""
    n_reviewed = len(human)
    n_unsure = sum(1 for v in human.values() if v == "unsure")
    compared = {cid: h for cid, h in human.items() if h != "unsure"}
    disagreements = [{"crop_id": cid, "ai": ai[cid], "human": h}
                     for cid, h in sorted(compared.items()) if h != ai.get(cid)]
    n_agree = len(compared) - len(disagreements)
    overall = (n_agree / len(compared)) if compared else None

    def _frac(pairs: list[tuple[str, str]]) -> float | None:
        if not pairs:
            return None
        return sum(1 for a, h in pairs if a == h) / len(pairs)

    per_det: dict[str, list[tuple[str, str]]] = defaultdict(list)
    per_ai: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for cid, h in compared.items():
        a = ai[cid]
        det = cid.split("_", 1)[0]
        per_det[det].append((a, h))
        per_ai[a].append((a, h))
    return {
        "n_reviewed": n_reviewed,
        "n_unsure_human": n_unsure,
        "agreement": overall,
        "agreement_per_detector_class": {k: _frac(v) for k, v in sorted(per_det.items())},
        "agreement_per_ai_label": {k: _frac(v) for k, v in sorted(per_ai.items())},
        "disagreements": disagreements,
    }


def _load_silver(silver: Path) -> tuple[dict, dict]:
    meta = json.loads((silver / "silver_labels.json").read_text(encoding="utf-8"))
    index = json.loads((silver / "index.json").read_text(encoding="utf-8"))
    return meta, index


def _refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


def cmd_html(silver: Path, n: int, seed: int, out: Path) -> int:
    _refuse_overwrite(out)
    meta, index = _load_silver(silver)
    labels = meta["labels"]
    car_classes = list(meta.get("car_classes") or CAR_CLASSES)
    truck_classes = list(meta.get("truck_classes") or TRUCK_CLASSES)
    ids = sample_ids(labels, n, seed)

    cards = []
    for cid in ids:
        lab = labels[cid]
        det = lab["detector_class"]
        tod = lab["tod"]
        hbin = lab.get("hbin") or index[cid].get("hbin", "")
        ai = lab["label"]
        classes = car_classes if det == "car" else truck_classes
        jpg = (silver / "crops" / f"{cid}.jpg").read_bytes()
        b64 = base64.b64encode(jpg).decode("ascii")
        opts = []
        for c in list(classes) + ["unsure"]:
            sel = " selected" if c == ai else ""
            opts.append(f'<option value="{c}"{sel}>{c}</option>')
        cards.append(
            f'<div class="card" data-id="{cid}">'
            f'<img src="data:image/jpeg;base64,{b64}" alt="{cid}"/>'
            f'<div class="meta"><b>{cid}</b> · {det} · tod={tod} · hbin={hbin}<br/>'
            f'AI: <code>{ai}</code></div>'
            f'<label>human <select name="{cid}">{"".join(opts)}</select></label>'
            f"</div>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><title>Silver label review</title>
<style>
body{{font-family:system-ui,sans-serif;margin:1rem;background:#111;color:#eee}}
.grid{{display:flex;flex-wrap:wrap;gap:1rem}}
.card{{width:220px;background:#1c1c1c;padding:.6rem;border-radius:6px}}
.card img{{width:100%;height:auto;display:block;background:#000}}
.meta{{font-size:.85rem;margin:.4rem 0}}
select{{width:100%}}
#bar{{position:sticky;top:0;background:#222;padding:.6rem 1rem;margin:-1rem -1rem 1rem;display:flex;gap:1rem;align-items:center}}
button{{padding:.4rem .8rem;cursor:pointer}}
</style></head><body>
<div id="bar"><strong>Silver review</strong> (seed={seed}, n={len(ids)})
<button type="button" id="export">Export JSON</button></div>
<div class="grid">
{"".join(cards)}
</div>
<script>
const SEED = {seed};
document.getElementById("export").onclick = function () {{
  const items = {{}};
  document.querySelectorAll(".card").forEach(function (card) {{
    const id = card.getAttribute("data-id");
    items[id] = card.querySelector("select").value;
  }});
  const payload = {{schema: "silver-human-review-v1", seed: SEED, items: items}};
  const blob = new Blob([JSON.stringify(payload, null, 1)], {{type: "application/json"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "human_review.json";
  a.click();
  URL.revokeObjectURL(a.href);
}};
</script>
</body></html>
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(json.dumps({"wrote": str(out), "n": len(ids), "seed": seed}))
    return 0


def cmd_merge(silver: Path, review: Path, out: Path) -> int:
    _refuse_overwrite(out)
    meta, _index = _load_silver(silver)
    labels = meta["labels"]
    silver_path = silver / "silver_labels.json"
    before = silver_path.read_bytes()
    rev = json.loads(review.read_text(encoding="utf-8"))
    items = rev["items"]
    ai_str = {cid: str(labels[cid]["label"]) for cid in items}
    human = {cid: str(v) for cid, v in items.items()}
    result = agreement(ai_str, human)
    result["schema"] = "silver-review-v1"
    result["seed"] = rev.get("seed")
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    after = silver_path.read_bytes()
    if after != before:
        raise SystemExit("silver_labels.json was modified (bug)")
    print(json.dumps({k: result[k] for k in ("n_reviewed", "n_unsure_human", "agreement",
                                             "agreement_per_detector_class", "agreement_per_ai_label",
                                             "disagreements")}, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    hp = sub.add_parser("html", help="Write self-contained HTML reviewer")
    hp.add_argument("--silver", type=Path, required=True)
    hp.add_argument("--n", type=int, default=50)
    hp.add_argument("--seed", type=int, default=17)
    hp.add_argument("--out", type=Path, required=True)

    mp = sub.add_parser("merge", help="Merge human review into silver_review_v1.json")
    mp.add_argument("--silver", type=Path, required=True)
    mp.add_argument("--review", type=Path, required=True)
    mp.add_argument("--out", type=Path, required=True)

    a = ap.parse_args(argv)
    if a.cmd == "html":
        return cmd_html(a.silver, a.n, a.seed, a.out)
    return cmd_merge(a.silver, a.review, a.out)


if __name__ == "__main__":
    raise SystemExit(main())
