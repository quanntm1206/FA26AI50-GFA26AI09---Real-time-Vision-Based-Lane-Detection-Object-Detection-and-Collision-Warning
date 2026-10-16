"""crash_closed_loop_v1 determinism check: two captures of the same protocol without braking must give identical GT (gap, speeds within tol).
  python determinism_check.py <capA> <capB> [--tol 1e-3] [--prefix-only-until-brake]
With --prefix-only-until-brake, B may contain braking: rows are compared only while B's ego_braking is false."""
import argparse, json, math
from collections import defaultdict
from pathlib import Path


def rows(cap):
    out = defaultdict(list)
    for l in open(Path(cap) / "frames.jsonl", encoding="utf-8"):
        r = json.loads(l); out[r["episode"]].append(r)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--prefix-only-until-brake", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args(); A, B = rows(a.a), rows(a.b); res = {}
    for ep in sorted(set(A) | set(B)):
        ra, rb = A.get(ep, []), B.get(ep, [])
        if a.prefix_only_until_brake:
            rb = [r for r in rb if not r.get("ego_braking")]
        n = min(len(ra), len(rb)); worst = 0.0; first_bad = None
        for i in range(n):
            for k in ("gt_gap_m", "gt_speed_mps", "lead_speed_mps"):
                x, y = ra[i].get(k), rb[i].get(k)
                if x is None and y is None:
                    continue
                d = math.inf if (x is None) != (y is None) else abs(x - y)
                if d > worst:
                    worst = d
                if d > a.tol and first_bad is None:
                    first_bad = (i, k, x, y)
        res[ep] = {"rows_a": len(ra), "rows_b": len(rb), "compared": n, "max_abs_diff": worst, "first_bad": first_bad,
                   "identical": first_bad is None and (a.prefix_only_until_brake or len(ra) == len(rb))}
    res_all = {"tol": a.tol, "episodes": res, "all_identical": all(v["identical"] for v in res.values())}
    print(json.dumps(res_all, indent=1, default=str))
    if a.out:
        Path(a.out).write_text(json.dumps(res_all, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
