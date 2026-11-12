#!/usr/bin/env python3
"""Score a UAT CSV (one row per participant): SUS, CSAT, task success/time.

Usage (from the uat folder):
    python sus_score.py [sus_form.csv] [--out results] [--seed 20260101] [--boot 10000]

Refuses to run (exit 2) when there are no valid rows. Rows with invalid values
are reported and excluded; they never silently count.
Stdlib only.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from pathlib import Path

N_SUS = 10
N_TASKS = 5
SUS_MIN, SUS_MAX = 1, 5
CSAT_MIN, CSAT_MAX = 1, 5
CSAT_SATISFIED_MIN = 4
DEFAULT_SEED = 20260101
DEFAULT_BOOT = 10_000
CI_LEVEL = 0.95
MAX_TIME_S = 3600  # B5: sanity ceiling for a single task time, seconds

SUS_COLS = [f"sus_{i}" for i in range(1, N_SUS + 1)]
TASK_SUCCESS_COLS = [f"t{i}_success" for i in range(1, N_TASKS + 1)]
TASK_TIME_COLS = [f"t{i}_time_s" for i in range(1, N_TASKS + 1)]
REQUIRED_COLS = ["participant_id", *SUS_COLS, "csat", *TASK_SUCCESS_COLS, *TASK_TIME_COLS]

# Sauro & Lewis (2016) curved grading scale, as tabulated at
# https://measuringu.com/interpret-sus-score/  (lower bound, grade), descending.
GRADES = [
    (84.1, "A+"), (80.8, "A"), (78.9, "A-"), (77.2, "B+"), (74.1, "B"),
    (72.6, "B-"), (71.1, "C+"), (65.0, "C"), (62.7, "C-"), (51.7, "D"),
    (0.0, "F"),
]


def sus_score(items: list) -> float:
    """SUS of one participant (Brooke 1996): odd items x-1, even items 5-x, sum * 2.5. Items are integers 1..5."""
    if len(items) != N_SUS:
        raise ValueError(f"expected {N_SUS} SUS items, got {len(items)}")
    total = 0
    for i, x in enumerate(items, start=1):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or x != int(x) or not 1 <= x <= 5:
            raise ValueError(f"SUS item {i} must be an integer 1..5, got {x!r}")
        total += (x - 1) if i % 2 == 1 else (5 - x)
    return total * 2.5


def grade(score: float) -> str:
    """Sauro & Lewis (2016) curved letter grade (GRADES lower bounds, descending)."""
    for lo, g in GRADES:
        if score >= lo:
            return g
    return GRADES[-1][1]


def bootstrap_ci(values: list[float], seed: int, n_boot: int = DEFAULT_BOOT,
                 level: float = CI_LEVEL) -> tuple[float, float]:
    """Seeded percentile bootstrap CI of the mean."""
    rng = random.Random(seed)  # noqa: S311 - resampling, not crypto
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    alpha = (1 - level) / 2
    lo = means[int(alpha * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha) * n_boot))]
    return lo, hi


def _int(raw: str, name: str, lo: int, hi: int) -> int:
    s = (raw or "").strip()
    if s == "":
        raise ValueError(f"{name} is empty")
    try:
        v = float(s)
    except ValueError:
        raise ValueError(f"{name} not numeric: {s!r}") from None
    if v != int(v) or not lo <= v <= hi:
        raise ValueError(f"{name} out of range {lo}-{hi}: {s}")
    return int(v)


def parse_row(row: dict) -> dict:
    """Validate one CSV row; raise ValueError with the reason."""
    sus_items = [_int(row.get(c), c, SUS_MIN, SUS_MAX) for c in SUS_COLS]
    csat = _int(row.get("csat"), "csat", CSAT_MIN, CSAT_MAX)
    success, times = {}, {}
    for k in range(1, N_TASKS + 1):
        sc, tc = f"t{k}_success", f"t{k}_time_s"
        s = (row.get(sc) or "").strip()
        if s != "":
            success[k] = _int(s, sc, 0, 1)
        t = (row.get(tc) or "").strip()
        if t != "":
            try:
                tv = float(t)
            except ValueError:
                raise ValueError(f"{tc} not numeric: {t!r}") from None
            if not 0 < tv <= MAX_TIME_S:
                raise ValueError(f"{tc} out of range (0,{MAX_TIME_S}]: {t}")
            times[k] = tv
    return {"id": (row.get("participant_id") or "").strip(), "sus": sus_score(sus_items),
            "csat": csat, "success": success, "times": times}


def load(path: Path) -> tuple[list[dict], list[str]]:
    valid, errors = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLS if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"CSV missing columns: {', '.join(missing)}")
        for n, row in enumerate(reader, start=2):  # line 1 is the header
            if not any((v or "").strip() for v in row.values()):
                continue  # blank line
            try:
                valid.append(parse_row(row))
            except ValueError as e:
                errors.append(f"line {n} ({(row.get('participant_id') or '?').strip()}): {e}")
    return valid, errors


def summarize(rows: list[dict], seed: int = DEFAULT_SEED, n_boot: int = DEFAULT_BOOT) -> dict:
    if len(rows) < 1:
        raise ValueError("no valid rows")
    scores = [r["sus"] for r in rows]
    mean = statistics.fmean(scores)
    sd = statistics.stdev(scores) if len(scores) > 1 else None
    lo, hi = bootstrap_ci(scores, seed, n_boot)
    sat = sum(1 for r in rows if r["csat"] >= CSAT_SATISFIED_MIN)
    tasks = {}
    for k in range(1, N_TASKS + 1):
        outcomes = [r["success"][k] for r in rows if k in r["success"]]
        ok_times = [r["times"][k] for r in rows
                    if k in r["times"] and r["success"].get(k) == 1]
        tasks[f"t{k}"] = {
            "n_scored": len(outcomes),
            "success_rate": (sum(outcomes) / len(outcomes)) if outcomes else None,
            "n_timed_successes": len(ok_times),
            "median_time_s_successes": statistics.median(ok_times) if ok_times else None,
        }
    return {
        "n_valid": len(rows),
        "sus": {
            "per_participant": {(r["id"] or f"row{i + 1}"): r["sus"] for i, r in enumerate(rows)},
            "mean": mean, "sd": sd,
            "ci95_bootstrap": [lo, hi], "bootstrap_seed": seed, "bootstrap_resamples": n_boot,
            "grade_sauro_lewis_2016": grade(mean),
        },
        "csat": {"n_satisfied_4_5": sat, "pct_satisfied": 100.0 * sat / len(rows),
                 "mean": statistics.fmean(r["csat"] for r in rows)},
        "tasks": tasks,
    }


def _f(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def to_markdown(s: dict) -> str:
    sus = s["sus"]
    lines = [
        f"## UAT summary (n = {s['n_valid']})", "",
        "| Metric | Value |", "|---|---|",
        f"| SUS mean | {_f(sus['mean'])} |",
        f"| SUS SD | {_f(sus['sd'])} |",
        f"| SUS 95% bootstrap CI (seed {sus['bootstrap_seed']}) | "
        f"{_f(sus['ci95_bootstrap'][0])} - {_f(sus['ci95_bootstrap'][1])} |",
        f"| Grade (Sauro-Lewis 2016) | {sus['grade_sauro_lewis_2016']} |",
        f"| CSAT satisfied (4-5) | {_f(s['csat']['pct_satisfied'])}% "
        f"({s['csat']['n_satisfied_4_5']}/{s['n_valid']}) |",
        "", "| Task | n scored | Success rate | n timed (successes) | Median time (s) |",
        "|---|---|---|---|---|",
    ]
    for k, t in s["tasks"].items():
        sr = "n/a" if t["success_rate"] is None else f"{100 * t['success_rate']:.0f}%"
        lines.append(f"| {k.upper()} | {t['n_scored']} | {sr} | "
                     f"{t['n_timed_successes']} | {_f(t['median_time_s_successes'])} |")
    if s["n_valid"] < 8:
        lines += ["", "> Cảnh báo: n < 8, khoảng tin cậy rất rộng; chỉ dùng như tín hiệu định tính."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", nargs="?", default=str(here / "sus_form.csv"))
    ap.add_argument("--out", default=str(here / "results"))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--boot", type=int, default=DEFAULT_BOOT)
    a = ap.parse_args(argv)

    rows, errors = load(Path(a.csv))
    for e in errors:
        print(f"INVALID {e}", file=sys.stderr)
    print(f"n = {len(rows)} valid row(s), {len(errors)} rejected")
    if len(rows) < 1:
        print("Refusing to run: fewer than 1 valid row.", file=sys.stderr)
        return 2
    s = summarize(rows, a.seed, a.boot)
    s["rejected_rows"] = errors
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "uat_summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    md = to_markdown(s)
    (out / "uat_summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
