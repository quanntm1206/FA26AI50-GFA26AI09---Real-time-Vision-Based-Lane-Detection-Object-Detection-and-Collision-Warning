"""Check a Triết / Khang / integration submission folder against REQUIREMENTS.md.

Usage:
  python gates/gate_handoff.py --role triet --submission D:/handoff/triet_run01 [--out gate_report.json]
Exit code: 0 = READY (all requirements PASS), 2 = NOT_READY (any FAIL), 3 = INCOMPLETE (no FAIL, but PENDING/PROVISIONAL).
Never modifies the submission; refuses to overwrite an existing report.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checks import REGISTRY  # noqa: E402
from common import FAIL, PASS, PENDING, PROVISIONAL, Result, THRESHOLDS, sha256  # noqa: E402


def run(role: str, sub: Path) -> dict:
    results = []
    for req, fn in REGISTRY[role]:
        try:
            results.append(fn(sub, role))
        except Exception as exc:  # a malformed submission must produce FAIL, never crash the gate
            results.append(Result(req, FAIL, [f"check crashed: {type(exc).__name__}: {exc}"]))
    statuses = [r.status for r in results]
    overall = "READY" if all(s == PASS for s in statuses) else "NOT_READY" if FAIL in statuses else "INCOMPLETE"
    return {"schema": "handoff-gate-report-v1", "role": role, "submission": str(sub), "overall": overall,
            "created_utc": datetime.now(timezone.utc).isoformat(), "gate_sha256": sha256(Path(__file__)),
            "checks_sha256": sha256(Path(__file__).with_name("checks.py")), "thresholds": THRESHOLDS,
            "counts": {s: statuses.count(s) for s in (PASS, FAIL, PENDING, PROVISIONAL)},
            "results": [r.to_dict() for r in results]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", required=True, choices=sorted(REGISTRY))
    ap.add_argument("--submission", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if not a.submission.is_dir():
        ap.error(f"submission folder not found: {a.submission}")
    report = run(a.role, a.submission.resolve())
    for r in report["results"]:
        print(f"{r['req']:7s} {r['status']:11s} {'; '.join(r['details'][:3])}")
    print(f"OVERALL {report['overall']}  {report['counts']}")
    if a.out:
        if a.out.exists():
            raise SystemExit(f"refusing to overwrite {a.out}")
        a.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"READY": 0, "NOT_READY": 2, "INCOMPLETE": 3}[report["overall"]]


if __name__ == "__main__":
    raise SystemExit(main())
