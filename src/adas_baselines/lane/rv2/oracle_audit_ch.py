"""Post-lock oracle audit: compare locked visual labels with sealed CARLA geometry. Refuses to run without the lock.

Usage: python oracle_audit_ch.py --capture dev_town04_v1 --labels dev_town04_v2
Writes oracle_audit_<labels>.json (no overwrite). Oracle is never fed back into labels or predictor.
"""
# Vendored by scripts/lane/vendor_rv2.py from ch_near_wheel_pipeline_20261002/oracle_audit_ch.py (sha256 b404c29e107e01d04d34fd6b8dcbd1f733ef8ce25a4fe074584b58b4754e2a8d).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .paths import art  # noqa: E402  (rv2 vendoring)
HERE = art("ch_near_wheel_pipeline_20261002")  # rv2 vendoring: original artifact location


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--labels", required=True)
    a = ap.parse_args()
    lp, lockp = HERE / f"labels_{a.labels}.json", HERE / f"labels_{a.labels}.lock.json"
    lock = json.loads(lockp.read_text(encoding="utf-8"))
    if sha(lp) != lock["labels_sha256"]:
        raise SystemExit("labels changed after lock; refusing")
    out = HERE / f"oracle_audit_{a.labels}.json"
    if out.exists():
        raise SystemExit("audit exists")
    labels = json.loads(lp.read_text(encoding="utf-8"))
    cap = HERE / a.capture
    strata = defaultdict(Counter)
    reasons_by = defaultdict(Counter)
    disagree = []
    for ep in labels["episodes"]:
        for f in ep["frames"]:
            o = json.loads((cap / ep["episode_id"] / "sealed_oracle" / f"{f['index']:03d}.json").read_text(encoding="utf-8"))
            oc = o.get("oracle_crossed")
            keys = ("all", ep["route"], ep["side"], ep["maneuver"], f"{ep['route']}/{ep['side']}")
            for k in keys:
                strata[k]["frames"] += 1
                strata[k]["oracle_crossed"] += bool(oc)
                if f["label"] == "unknown":
                    strata[k]["unknown"] += 1
                    strata[k]["unknown_while_oracle_crossed"] += bool(oc)
                    for r in f["reason_codes"]:
                        reasons_by[k][r] += 1
                else:
                    strata[k]["labeled"] += 1
                    agree = (f["label"] == "crossed") == bool(oc)
                    strata[k]["agree"] += agree
                    if not agree and k == "all":
                        disagree.append({"episode": ep["episode_id"], "index": f["index"], "label": f["label"],
                                         "oracle_signed_m": o.get("signed_beyond_boundary_m"), "margin_px": f.get("margin_px")})
    summary = {}
    for k, c in strata.items():
        summary[k] = {**c, "coverage": round(c["labeled"] / c["frames"], 4),
                      "agreement_on_labeled": round(c["agree"] / c["labeled"], 4) if c["labeled"] else None,
                      "unknown_reasons": dict(reasons_by[k])}
    doc = {"schema": "quan-near-wheel-oracle-audit-v1", "labels": a.labels, "labels_sha256": lock["labels_sha256"],
           "lock_utc": lock["locked_utc"], "oracle_definition": "signed distance of front-wheel contact beyond the query-side lane edge (map lane_width/2)",
           "summary": summary, "disagreements": disagree[:200], "disagreement_count": len(disagree)}
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    s = summary["all"]
    print(json.dumps({"coverage": s["coverage"], "agreement_on_labeled": s["agreement_on_labeled"],
                      "disagreements": len(disagree), "unknown_reasons": s["unknown_reasons"]}))
    for k in sorted(summary):
        if k != "all":
            print(f"{k:16} cov={summary[k]['coverage']:.3f} agree={summary[k]['agreement_on_labeled']} oracle_crossed={summary[k]['oracle_crossed']}/{summary[k]['frames']}")


if __name__ == "__main__":
    main()
